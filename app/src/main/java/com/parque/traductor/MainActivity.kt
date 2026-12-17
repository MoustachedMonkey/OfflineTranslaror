package com.parque.traductor

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.*
import com.google.mlkit.common.model.DownloadConditions
import com.google.mlkit.nl.languageid.LanguageIdentification
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.TranslatorOptions
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import java.io.File
import java.util.Locale
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

// Colores
private val BG = Color.rgb(18, 18, 20)
private val CARD = Color.rgb(32, 32, 36)
private val ACCENT = Color.rgb(66, 133, 244)
private val RED = Color.rgb(234, 67, 53)
private val GREEN = Color.rgb(52, 168, 83)
private val TEXT = Color.WHITE
private val DIM = Color.rgb(150, 150, 158)

class MainActivity : Activity() {
    data class Mode(val chip: String, val desc: String, val asr: String, val src: String, val tgt: String, val speak: Boolean)
    private val modes = listOf(
        Mode("Francés", "Escucha francés y lo traduce al español", "fr", "fr", "es", false),
        Mode("Inglés", "Escucha inglés y lo traduce al español", "en", "en", "es", false),
        Mode("Auto", "Detecta francés o inglés y lo traduce al español", "", "auto", "es", false),
        Mode("Hablo yo", "Hablas en español y lo dice en francés", "es", "es", "fr", true),
    )

    private val scope = MainScope()
    private val prefs by lazy { getSharedPreferences("cfg", MODE_PRIVATE) }
    private val root by lazy { File(filesDir, "models").apply { mkdirs() } }
    private val vadFile by lazy { File(root, "silero_vad.onnx") }

    private fun client(s: String, t: String) = Translation.getClient(
        TranslatorOptions.Builder().setSourceLanguage(s).setTargetLanguage(t).build())
    private val translators = mapOf(
        "fr>es" to client(TranslateLanguage.FRENCH, TranslateLanguage.SPANISH),
        "en>es" to client(TranslateLanguage.ENGLISH, TranslateLanguage.SPANISH),
        "es>fr" to client(TranslateLanguage.SPANISH, TranslateLanguage.FRENCH),
    )
    private val translatorReady = mutableSetOf<String>()
    private val langId by lazy { LanguageIdentification.getClient() }
    private var tts: TextToSpeech? = null

    private var modeIdx: Int
        get() = prefs.getInt("mode", 0)
        set(v) { prefs.edit().putInt("mode", v).apply() }
    private var modelIdx: Int
        get() = prefs.getInt("model", 0)
        set(v) { prefs.edit().putInt("model", v).apply() }
    private fun mode() = modes[modeIdx]
    private fun model() = MODELS[modelIdx]

    // Vistas
    private lateinit var chips: List<TextView>
    private lateinit var modeDesc: TextView
    private lateinit var liveOut: TextView
    private lateinit var liveIn: TextView
    private lateinit var outScroll: ScrollView
    private lateinit var inScroll: ScrollView
    private lateinit var history: LinearLayout
    private lateinit var mic: TextView
    private lateinit var status: TextView
    private var dialogRefresh: (() -> Unit)? = null

    // Reconocimiento
    private var recognizer: OfflineRecognizer? = null
    private var loadedKey: String? = null
    private var listenJob: Job? = null
    /** Descargas en marcha (pueden ser varias a la vez), visibles en la pantalla principal y en ajustes. */
    private class Dl(var done: Long = 0, var total: Long = 0, var phase: String = "Conectando…", var error: Boolean = false)
    private val downloads = LinkedHashMap<String, Dl>()
    private val vadLock = kotlinx.coroutines.sync.Mutex()
    private lateinit var dlPanel: LinearLayout
    @Volatile private var lastDlUi = 0L
    private val finals = ConcurrentLinkedQueue<Pair<Int, FloatArray>>()
    private val partial = AtomicReference<Pair<Int, FloatArray>?>(null)
    private val lastFinal = AtomicInteger(0)
    private var shownPartial = 0

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
    private fun round(color: Int, radius: Int) = GradientDrawable().apply { setColor(color); cornerRadius = dp(radius).toFloat() }

    override fun onCreate(s: Bundle?) {
        super.onCreate(s)
        window.statusBarColor = BG; window.navigationBarColor = BG
        buildUi()
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED)
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
        tts = TextToSpeech(this) { if (it == TextToSpeech.SUCCESS) tts?.language = Locale.FRENCH }
        translators.forEach { (k, t) ->
            t.downloadModelIfNeeded(DownloadConditions.Builder().build())
                .addOnSuccessListener { translatorReady += k; refresh() }
        }
        refresh()
    }

    // ---------- Interfaz ----------
    private fun buildUi() {
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setBackgroundColor(BG)
            setPadding(dp(16), dp(28), dp(16), dp(16))
        }
        // Cabecera
        val header = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }
        header.addView(TextView(this).apply {
            text = "OfflineTraductor"; textSize = 24f; setTextColor(TEXT); setTypeface(null, Typeface.BOLD)
        }, LinearLayout.LayoutParams(0, -2, 1f))
        header.addView(TextView(this).apply {
            text = "🎚"; textSize = 24f; setTextColor(DIM); setPadding(dp(12), dp(4), dp(8), dp(4))
            setOnClickListener { openMicSettings() }
        })
        header.addView(TextView(this).apply {
            text = "⚙"; textSize = 26f; setTextColor(DIM); setPadding(dp(12), dp(4), dp(4), dp(4))
            setOnClickListener { openSettings() }
        })
        col.addView(header)

        // Selector de modo
        val chipRow = LinearLayout(this).apply { setPadding(0, dp(16), 0, dp(6)) }
        chips = modes.mapIndexed { i, m ->
            TextView(this).apply {
                text = m.chip; textSize = 15f; gravity = Gravity.CENTER
                setPadding(0, dp(10), 0, dp(10))
                setOnClickListener { if (listenJob == null) { modeIdx = i; refresh() } }
            }.also {
                chipRow.addView(it, LinearLayout.LayoutParams(0, -2, 1f).apply { setMargins(dp(3), 0, dp(3), 0) })
            }
        }
        col.addView(chipRow)
        modeDesc = TextView(this).apply { textSize = 13f; setTextColor(DIM); setPadding(dp(4), 0, 0, dp(12)) }
        col.addView(modeDesc)

        // Tarjeta en directo
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; background = round(CARD, 20)
            setPadding(dp(18), dp(14), dp(18), dp(14))
        }
        // Cada texto en su zona con desplazamiento: cuando no cabe, sube y se ve siempre lo último
        liveOut = TextView(this).apply { textSize = 28f; setTextColor(TEXT); setTypeface(null, Typeface.BOLD) }
        liveIn = TextView(this).apply { textSize = 15f; setTextColor(DIM) }
        outScroll = ScrollView(this).apply { isVerticalScrollBarEnabled = false; addView(liveOut) }
        inScroll = ScrollView(this).apply { isVerticalScrollBarEnabled = false; addView(liveIn) }
        card.addView(outScroll, LinearLayout.LayoutParams(-1, 0, 3f))
        card.addView(View(this).apply { setBackgroundColor(Color.rgb(50, 50, 56)) },
            LinearLayout.LayoutParams(-1, dp(1)).apply { topMargin = dp(8); bottomMargin = dp(8) })
        card.addView(inScroll, LinearLayout.LayoutParams(-1, 0, 1f))
        col.addView(card, LinearLayout.LayoutParams(-1, 0, 1.4f))

        // Historial
        history = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(4), dp(8), dp(4), 0) }
        col.addView(ScrollView(this).apply { addView(history) }, LinearLayout.LayoutParams(-1, 0, 1f))

        // Descargas en curso
        dlPanel = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        col.addView(dlPanel)

        // Botón de micro
        mic = TextView(this).apply {
            text = "🎤"; textSize = 34f; gravity = Gravity.CENTER
            background = GradientDrawable().apply { shape = GradientDrawable.OVAL; setColor(ACCENT) }
            setOnClickListener { toggle() }
        }
        val micWrap = LinearLayout(this).apply { gravity = Gravity.CENTER; setPadding(0, dp(10), 0, 0) }
        micWrap.addView(mic, LinearLayout.LayoutParams(dp(84), dp(84)))
        col.addView(micWrap)
        status = TextView(this).apply { textSize = 13f; setTextColor(DIM); gravity = Gravity.CENTER; setPadding(0, dp(8), 0, 0) }
        col.addView(status)
        setContentView(col)
    }

    private fun refresh() {
        chips.forEachIndexed { i, c ->
            val on = i == modeIdx
            c.background = round(if (on) ACCENT else CARD, 18)
            c.setTextColor(if (on) Color.WHITE else DIM)
            c.alpha = if (listenJob != null && !on) 0.4f else 1f
        }
        modeDesc.text = mode().desc
        val listening = listenJob != null
        (mic.background as GradientDrawable).setColor(if (listening) RED else ACCENT)
        mic.text = if (listening) "■" else "🎤"
        if (!listening && liveOut.text.isEmpty()) {
            liveOut.text = ""; liveIn.text = "Pulsa el micrófono y acerca el móvil a quien hable."
        }
        if (!listening) status.text = when {
            !isDownloaded(root, model()) -> "Descarga un modelo de voz en ⚙ (con wifi)"
            !translatorReady.containsAll(needed(mode())) -> "Falta el traductor: abre la app con wifi una vez"
            else -> "Listo · ${model().name} · sin internet"
        }
        renderDownloads(dlPanel)
        dialogRefresh?.invoke()
    }

    private fun dlRow(m: AsrModel, d: Dl): View {
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(0, dp(6), 0, dp(2)) }
        val mb = if (d.total > 0) " · ${d.done / 1_000_000} de ${d.total / 1_000_000} MB" else if (d.done > 0) " · ${d.done / 1_000_000} MB" else ""
        box.addView(TextView(this).apply {
            text = "${m.name}: ${d.phase}" + if (d.phase.startsWith("Descargando")) mb else ""
            textSize = 12f; setTextColor(if (d.error) RED else DIM)
        })
        if (!d.error) box.addView(ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 1000; progressTintList = android.content.res.ColorStateList.valueOf(GREEN)
            indeterminateTintList = android.content.res.ColorStateList.valueOf(GREEN)
            if (d.total > 0 && d.phase.startsWith("Descargando")) progress = (d.done * 1000 / d.total).toInt()
            else isIndeterminate = true
        }, LinearLayout.LayoutParams(-1, dp(8)))
        return box
    }

    private fun renderDownloads(panel: LinearLayout) {
        panel.removeAllViews()
        downloads.forEach { (id, d) -> MODELS.find { it.id == id }?.let { panel.addView(dlRow(it, d)) } }
    }

    private fun needed(m: Mode) = if (m.src == "auto") setOf("fr>es", "en>es") else setOf("${m.src}>${m.tgt}")

    // ---------- Métricas ----------
    private fun stats(m: AsrModel, cfg: String = cfgName()) = Stats.load(prefs.getString("stats_${m.id}|$cfg", null))
    private fun saveStats(m: AsrModel, st: Stats, cfg: String) { prefs.edit().putString("stats_${m.id}|$cfg", st.save()).apply() }
    private fun allStats(m: AsrModel) = prefs.all.keys.filter { it.startsWith("stats_${m.id}|") }
        .map { it.substringAfter("|") to Stats.load(prefs.getString(it, null)) }.sortedBy { it.second.rtf }

    // ---------- Ajustes de micrófono ----------
    private val SOURCES = listOf(
        Triple("Voz", MediaRecorder.AudioSource.VOICE_RECOGNITION, "Modo de Android pensado para dictado. Procesado ligero."),
        Triple("Llamada", MediaRecorder.AudioSource.VOICE_COMMUNICATION, "Usa la cancelación de ruido de las llamadas del móvil."),
        Triple("Sin procesar", MediaRecorder.AudioSource.UNPROCESSED, "Audio bruto, sin filtros del sistema."),
        Triple("Normal", MediaRecorder.AudioSource.MIC, "Micrófono estándar, con el procesado que decida el fabricante."),
    )
    private val SENS = listOf(Triple("Baja", 0.6f, "Solo voz clara; ignora más música y ruido."),
        Triple("Normal", 0.45f, "Equilibrado."), Triple("Alta", 0.3f, "Capta voz lejana o floja, pero también más ruido."))
    private fun pi(k: String, d: Int) = prefs.getInt(k, d)
    private fun pb(k: String) = prefs.getBoolean(k, false)
    private fun denoiseFile(k: Int) = File(root, DENOISERS[k].file)
    /** Nombre corto de la configuración, para guardar las métricas aparte. */
    private fun cfgName() = listOfNotNull(SOURCES[pi("src", 0)].first,
        if (pb("ns")) "supresor" else null, if (pb("agc")) "volumen auto" else null,
        if (pi("den", 0) > 0) DENOISERS[pi("den", 0)].label else null,
        "sensib. " + SENS[pi("sens", 1)].first.lowercase()).joinToString(" · ")

    private fun openMicSettings() {
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(18), dp(20), dp(18), dp(16)) }
        box.addView(TextView(this).apply { text = "Micrófono y ruido"; textSize = 22f; setTextColor(TEXT); setTypeface(null, Typeface.BOLD) })
        box.addView(TextView(this).apply {
            text = "Las métricas se guardan por separado para cada combinación, así puedes comparar con el mismo vídeo."
            textSize = 13f; setTextColor(DIM); setPadding(0, dp(4), 0, dp(8))
        })
        val body = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        box.addView(ScrollView(this).apply { addView(body) }, LinearLayout.LayoutParams(-1, 0, 1f))
        val cfgLine = TextView(this).apply { textSize = 12f; setTextColor(ACCENT); setPadding(0, dp(10), 0, 0) }
        box.addView(cfgLine)
        val close = TextView(this).apply { text = "Cerrar"; textSize = 15f; setTextColor(DIM); gravity = Gravity.CENTER; setPadding(0, dp(14), 0, 0) }
        box.addView(close)

        lateinit var render: () -> Unit
        fun section(t: String) = body.addView(TextView(this).apply {
            text = t; textSize = 14f; setTextColor(TEXT); setTypeface(null, Typeface.BOLD); setPadding(0, dp(16), 0, dp(6))
        })
        fun note(t: String) = body.addView(TextView(this).apply { text = t; textSize = 12f; setTextColor(DIM); setPadding(0, dp(4), 0, 0) })
        fun choice(key: String, def: Int, labels: List<String>, descs: List<String>) {
            val row = LinearLayout(this)
            labels.forEachIndexed { i, l ->
                val on = pi(key, def) == i
                row.addView(TextView(this).apply {
                    text = l; textSize = 13f; gravity = Gravity.CENTER; setPadding(dp(4), dp(9), dp(4), dp(9))
                    setTextColor(if (on) Color.WHITE else DIM); background = round(if (on) ACCENT else CARD, 14)
                    setOnClickListener { prefs.edit().putInt(key, i).apply(); onMicChanged(); render() }
                }, LinearLayout.LayoutParams(0, -2, 1f).apply { setMargins(dp(3), 0, dp(3), 0) })
            }
            body.addView(row); note(descs[pi(key, def)])
        }
        fun toggle(key: String, title: String, desc: String, available: Boolean) {
            val row = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL; setPadding(0, dp(6), 0, dp(6)) }
            val txt = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            txt.addView(TextView(this).apply { text = title; textSize = 15f; setTextColor(TEXT) })
            txt.addView(TextView(this).apply { text = if (available) desc else "No disponible en este móvil."; textSize = 12f; setTextColor(DIM) })
            row.addView(txt, LinearLayout.LayoutParams(0, -2, 1f))
            row.addView(Switch(this).apply {
                isChecked = pb(key) && available; isEnabled = available
                setOnCheckedChangeListener { _, v -> prefs.edit().putBoolean(key, v).apply(); onMicChanged(); render() }
            })
            body.addView(row)
        }
        render = {
            body.removeAllViews()
            section("Fuente del micrófono")
            choice("src", 0, SOURCES.map { it.first }, SOURCES.map { it.third })
            section("Filtros del móvil")
            toggle("ns", "Supresión de ruido", "Filtro de ruido de Android.", android.media.audiofx.NoiseSuppressor.isAvailable())
            toggle("agc", "Volumen automático", "Sube la voz cuando el altavoz está lejos.", android.media.audiofx.AutomaticGainControl.isAvailable())
            section("Limpieza de voz con IA (sin internet)")
            choice("den", 0, DENOISERS.map { it.label }, DENOISERS.map { it.desc })
            val k = pi("den", 0)
            if (k > 0) note(if (denoiseFile(k).exists()) "✓ Modelo descargado" else "Se descarga solo (muy pequeño). Necesita internet esta vez.")
            note("Ojo: limpiar el audio no siempre mejora el reconocimiento; compruébalo con las métricas y escuchando el resultado.")
            section("Sensibilidad para detectar voz")
            choice("sens", 1, SENS.map { it.first }, SENS.map { it.third })
            cfgLine.text = "Configuración actual: " + cfgName() +
                if (listenJob != null) "\nLos cambios se aplican al volver a pulsar el micrófono." else ""
        }
        render()
        val d = AlertDialog.Builder(this).setView(box).create()
        close.setOnClickListener { d.dismiss() }
        d.show()
        d.window?.setBackgroundDrawable(round(BG, 24))
        d.window?.setLayout((resources.displayMetrics.widthPixels * 0.94).toInt(), (resources.displayMetrics.heightPixels * 0.85).toInt())
    }

    /** Descarga el modelo de limpieza si hace falta. */
    private fun onMicChanged() {
        val k = pi("den", 0); if (k == 0) return
        val f = denoiseFile(k); if (f.exists()) return
        scope.launch {
            try { withContext(Dispatchers.IO) { download(DENOISE_BASE + DENOISERS[k].file, f) { _, _ -> } }
                Toast.makeText(this@MainActivity, "${DENOISERS[k].label} descargado", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) { Toast.makeText(this@MainActivity, "No se pudo descargar ${DENOISERS[k].label}", Toast.LENGTH_LONG).show() }
        }
    }
    private fun x(v: Double) = "%.2f×".format(v)
    private fun sec(v: Double) = "%.2f s".format(v)

    // ---------- Ajustes (modelos) ----------

    private fun pill(t: String, color: Int) = TextView(this).apply {
        text = t; textSize = 10f; setTextColor(Color.WHITE); setTypeface(null, Typeface.BOLD)
        setPadding(dp(8), dp(3), dp(8), dp(3)); background = round(color, 10)
    }

    private fun bigButton(t: String, color: Int) = TextView(this).apply {
        text = t; textSize = 15f; gravity = Gravity.CENTER; setTextColor(Color.WHITE)
        setTypeface(null, Typeface.BOLD); setPadding(dp(8), dp(14), dp(8), dp(14)); background = round(color, 14)
    }

    private fun openSettings() {
        var view = modelIdx
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(18), dp(20), dp(18), dp(16)) }
        box.addView(TextView(this).apply {
            text = "Modelos de voz"; textSize = 22f; setTextColor(TEXT); setTypeface(null, Typeface.BOLD)
        })
        box.addView(TextView(this).apply {
            text = "Toca uno para verlo, ⓘ para su información y métricas."; textSize = 13f; setTextColor(DIM)
            setPadding(0, dp(4), 0, dp(12))
        })
        val list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        box.addView(ScrollView(this).apply { addView(list) }, LinearLayout.LayoutParams(-1, 0, 1f))
        val st = TextView(this).apply { textSize = 13f; setTextColor(DIM); setPadding(0, dp(10), 0, dp(10)) }
        box.addView(st)
        val btnRow = LinearLayout(this)
        val use = bigButton("", ACCENT); val act = bigButton("", CARD)
        btnRow.addView(use, LinearLayout.LayoutParams(0, -2, 1f).apply { rightMargin = dp(6) })
        btnRow.addView(act, LinearLayout.LayoutParams(0, -2, 1f).apply { leftMargin = dp(6) })
        box.addView(btnRow)
        val close = TextView(this).apply {
            text = "Cerrar"; textSize = 15f; setTextColor(DIM); gravity = Gravity.CENTER; setPadding(0, dp(14), 0, 0)
        }
        box.addView(close)

        lateinit var render: () -> Unit
        render = {
            list.removeAllViews()
            MODELS.forEachIndexed { i, m ->
                val ok = isDownloaded(root, m); val sel = i == view; val inUse = i == modelIdx && ok
                val card = LinearLayout(this).apply {
                    gravity = Gravity.CENTER_VERTICAL; setPadding(dp(14), dp(12), dp(8), dp(12))
                    background = GradientDrawable().apply {
                        setColor(CARD); cornerRadius = dp(14).toFloat()
                        if (sel) setStroke(dp(2), ACCENT)
                    }
                    setOnClickListener { view = i; render() }
                }
                val left = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
                left.addView(TextView(this).apply { text = m.name; textSize = 16f; setTextColor(TEXT); setTypeface(null, Typeface.BOLD) })
                val sts = stats(m)
                left.addView(TextView(this).apply {
                    text = m.size + " · " + m.tag + if (sts.finals > 0) " · medido ${x(sts.rtf)}" else ""
                    textSize = 12f; setTextColor(DIM); setPadding(0, dp(2), 0, dp(6))
                })
                val pills = LinearLayout(this)
                if (inUse) pills.addView(pill("EN USO", ACCENT), LinearLayout.LayoutParams(-2, -2).apply { rightMargin = dp(6) })
                pills.addView(if (ok) pill("DESCARGADO", GREEN) else pill("NO DESCARGADO", Color.rgb(70, 70, 76)))
                left.addView(pills)
                downloads[m.id]?.let { left.addView(dlRow(m, it)) }
                card.addView(left, LinearLayout.LayoutParams(0, -2, 1f))
                card.addView(TextView(this).apply {
                    text = "ⓘ"; textSize = 24f; setTextColor(ACCENT); setPadding(dp(14), dp(6), dp(10), dp(6))
                    setOnClickListener { showInfo(m) { render() } }
                })
                list.addView(card, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(8) })
            }
            val m = MODELS[view]; val ok = isDownloaded(root, m)
            val busy = downloads[m.id]?.error == false
            val idle = !busy && listenJob == null
            use.text = when { !ok -> "Usar"; view == modelIdx -> "★ En uso"; else -> "Usar este" }
            use.alpha = if (idle && ok && view != modelIdx) 1f else 0.35f
            use.isEnabled = idle && ok && view != modelIdx
            act.text = if (busy) "Descargando…" else if (ok) "Borrar" else "⬇ Descargar"
            act.setTextColor(if (ok) RED else Color.WHITE)
            act.background = round(if (ok) CARD else GREEN, 14)
            val canAct = !busy && (!ok || listenJob == null)  // se puede descargar mientras escuchas
            act.alpha = if (canAct) 1f else 0.35f; act.isEnabled = canAct
            if (busy) act.background = round(CARD, 14)
            st.text = "Traductores sin conexión: ${translatorReady.size}/3 listos" +
                if (downloads.isNotEmpty()) " · ${downloads.size} descarga(s) en marcha" else ""
        }
        use.setOnClickListener { modelIdx = view; refresh() }
        act.setOnClickListener {
            val m = MODELS[view]
            if (isDownloaded(root, m)) AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setMessage("¿Borrar ${m.name}? Tendrás que volver a descargarlo con wifi.")
                .setPositiveButton("Borrar") { _, _ -> downloadOrDelete(m) }.setNegativeButton("Cancelar", null).show()
            else downloadOrDelete(m)
        }
        dialogRefresh = render; render()
        val d = AlertDialog.Builder(this).setView(box)
            .setOnDismissListener { dialogRefresh = null }
            .create()
        close.setOnClickListener { d.dismiss() }
        d.show()
        d.window?.setBackgroundDrawable(round(BG, 24))
        d.window?.setLayout((resources.displayMetrics.widthPixels * 0.94).toInt(), (resources.displayMetrics.heightPixels * 0.85).toInt())
    }

    private fun showInfo(m: AsrModel, after: () -> Unit) {
        val cur = cfgName()
        val others = allStats(m).filter { it.first != cur && it.second.finals > 0 }
        val s = stats(m)
        val metrics = (if (s.finals == 0 && s.loads == 0) "Aún no hay métricas con la configuración actual."
        else buildString {
            append("Velocidad media: ${x(s.rtf)}  ")
            append(when { s.rtf == 0.0 -> ""; s.rtf < 0.3 -> "(va sobrado)"; s.rtf < 0.7 -> "(va bien)"; s.rtf < 1 -> "(justo)"; else -> "(se retrasa)" })
            append("\nMejor / peor trozo: ${x(s.best)} / ${x(s.worst)}")
            append("\nFrases procesadas: ${s.finals} (${"%.0f".format(s.audio)} s de audio)")
            append("\nCálculo total: ${sec(s.calc)}")
            if (s.drafts > 0) append("\nBorradores en directo: ${s.drafts}, ${sec(s.draftCalc / s.drafts)} de media cada uno")
            append("\nTiempo de carga: ${sec(s.lastLoad)} (cargado ${s.loads} veces)")
            if (s.lastUsed > 0) append("\nÚltimo uso: " + java.text.DateFormat.getDateTimeInstance().format(java.util.Date(s.lastUsed)))
        }) + (if (others.isEmpty()) "" else "\n\nCon otras configuraciones:\n" +
            others.joinToString("\n") { (c, o) -> "• $c: ${x(o.rtf)}, ${o.finals} frases" }) +
            "\n\nLa velocidad es tiempo de cálculo ÷ duración del audio: 0,10× = tarda 1 s por cada 10 s de voz."
        val tv = TextView(this).apply {
            textSize = 14f; setTextColor(TEXT); setPadding(dp(22), dp(10), dp(22), dp(10))
            val sb = SpannableStringBuilder()
            fun head(h: String) { val a = sb.length; sb.append(h).append("\n"); sb.setSpan(ForegroundColorSpan(ACCENT), a, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE) }
            head("${m.size} · ${m.tag}"); sb.append(m.info).append("\n\n")
            head("Métricas en tu móvil · $cur"); sb.append(metrics)
            text = sb
        }
        AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
            .setTitle(m.name).setView(ScrollView(this).apply { addView(tv) })
            .setPositiveButton("Cerrar", null)
            .setNeutralButton("Borrar métricas") { _, _ ->
                prefs.edit().apply { prefs.all.keys.filter { it.startsWith("stats_${m.id}|") }.forEach { remove(it) } }.apply(); after() }
            .show()
    }

    private fun downloadOrDelete(m: AsrModel) {
        if (downloads[m.id]?.error == false) return
        if (isDownloaded(root, m)) {
            if (loadedKey?.startsWith(m.id + "/") == true) { recognizer?.release(); recognizer = null; loadedKey = null }
            modelDir(root, m).deleteRecursively(); refresh(); return
        }
        val d = Dl(); downloads[m.id] = d; refresh()
        val ui = {  // como mucho 2 refrescos por segundo
            val now = System.currentTimeMillis()
            if (now - lastDlUi > 500) { lastDlUi = now; scope.launch { refresh() } }
        }
        scope.launch {
            try {
                withContext(Dispatchers.IO) {
                    vadLock.lock()
                    try { if (!vadFile.exists()) download(VAD_URL, vadFile) { _, _ -> } } finally { vadLock.unlock() }
                    val arc = File(root, m.archive + ".tar.bz2")
                    d.phase = "Descargando"
                    download("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${m.archive}.tar.bz2", arc) { done, total ->
                        d.done = done; d.total = total; ui()
                    }
                    d.phase = "Descomprimiendo… (un par de minutos)"; scope.launch { refresh() }
                    modelDir(root, m).deleteRecursively()
                    extractTarBz2(arc, root); arc.delete()
                    File(modelDir(root, m), ".ok").createNewFile()
                }
                downloads.remove(m.id)
                if (!isDownloaded(root, model())) modelIdx = MODELS.indexOf(m)  // si no había ninguno en uso, usa este
                Toast.makeText(this@MainActivity, "${m.name} descargado", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) {
                d.phase = "Error: ${e.message}"; d.error = true; refresh()
                delay(8000); if (downloads[m.id] === d) downloads.remove(m.id)
            }
            refresh()
        }
    }

    // ---------- Escucha ----------
    private fun toggle() {
        if (listenJob != null) { listenJob?.cancel(); listenJob = null; refresh(); return }
        if (!isDownloaded(root, model())) {
            val any = MODELS.indexOfFirst { isDownloaded(root, it) }
            if (any >= 0) modelIdx = any
        }
        if (!isDownloaded(root, model()) || !vadFile.exists()) {
            Toast.makeText(this, "Primero descarga un modelo de voz", Toast.LENGTH_SHORT).show(); openSettings(); return
        }
        start()
    }

    private fun start() {
        val m = model(); val md = mode()
        finals.clear(); partial.set(null); lastFinal.set(0); shownPartial = 0
        resetPara(); paraClosed = false
        liveOut.text = ""; liveIn.text = ""
        var audio = 0.0; var calc = 0.0
        val job = scope.launch {
            refresh()
            status.text = "Cargando ${m.name}…"
            val cfg = cfgName()
            val st = stats(m, cfg); st.lastUsed = System.currentTimeMillis()
            val dk = pi("den", 0)
            val den = if (dk > 0 && denoiseFile(dk).exists()) withContext(Dispatchers.Default) {
                runCatching { buildDenoiser(denoiseFile(dk), dk) }.getOrNull() } else null
            if (dk > 0 && den == null) Toast.makeText(this@MainActivity, "Limpieza IA no disponible, sigo sin ella", Toast.LENGTH_SHORT).show()
            val tl = System.nanoTime()
            val rec = withContext(Dispatchers.Default) {
                val key = m.id + "/" + md.asr
                if (loadedKey != key) {
                    recognizer?.release(); recognizer = buildRecognizer(root, m, 4, md.asr); loadedKey = key
                    st.loads++; st.lastLoad = (System.nanoTime() - tl) / 1e9
                }
                recognizer!!
            }
            saveStats(m, st, cfg)
            status.text = "Escuchando con ${m.name}…"
            var last = ""
            val wake = Channel<Unit>(Channel.CONFLATED)
            fun decode(samples: FloatArray): String {
                val clean = if (den != null) denoise(den, samples) else samples
                val st = rec.createStream(); st.acceptWaveform(clean, 16000); rec.decode(st)
                val t = rec.getResult(st).text.trim(); st.release(); return t
            }
            // Trabajador: primero frases cerradas, luego el borrador más reciente
            val worker = launch(Dispatchers.Default) {
                for (w in wake) while (isActive) {
                    val f = finals.poll()
                    if (f != null && f.second.isEmpty()) {  // pausa larga: cerrar párrafo
                        withContext(Dispatchers.Main) { closePara(md) }; continue
                    }
                    if (f != null) {
                        val a = System.nanoTime(); val text = decode(f.second)
                        val c = (System.nanoTime() - a) / 1e9; val au = f.second.size / 16000.0
                        calc += c; audio += au
                        lastFinal.set(f.first)
                        withContext(Dispatchers.Main) {
                            st.addFinal(au, c); saveStats(m, st, cfg)
                            last = "último ${"%.1f".format(au)} s → ${sec(c)}"
                            status.text = "${m.name} · velocidad ${x(calc / audio)} · $last"
                            onFinal(text, md)
                        }
                        continue
                    }
                    val p = partial.getAndSet(null) ?: break
                    if (p.first <= lastFinal.get()) continue
                    val a2 = System.nanoTime(); val text = decode(p.second)
                    val c2 = (System.nanoTime() - a2) / 1e9
                    withContext(Dispatchers.Main) { st.drafts++; st.draftCalc += c2 }
                    withContext(Dispatchers.Main) { if (p.first > lastFinal.get()) onPartial(text, md) }
                }
            }
            withContext(Dispatchers.IO) { capture { wake.trySend(Unit) } }
            wake.trySend(Unit); delay(300); wake.close(); worker.join()
            closePara(md); saveStats(m, st, cfg); den?.release()
        }
        listenJob = job
        job.invokeOnCompletion { scope.launch { if (listenJob === job) listenJob = null; refresh() } }
    }

    /** Micro → VAD. Mientras alguien habla, cada 0,5 s manda un borrador; al cerrar la frase, la versión final. */
    private suspend fun capture(wake: () -> Unit) {
        val vad = buildVad(vadFile, 12f, SENS[pi("sens", 1)].second)
        val minBuf = AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        @Suppress("MissingPermission")
        val rec = AudioRecord(SOURCES[pi("src", 0)].second, 16000,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, 16000))
        val ns = if (pb("ns") && android.media.audiofx.NoiseSuppressor.isAvailable())
            android.media.audiofx.NoiseSuppressor.create(rec.audioSessionId)?.apply { enabled = true } else null
        val agc = if (pb("agc") && android.media.audiofx.AutomaticGainControl.isAvailable())
            android.media.audiofx.AutomaticGainControl.create(rec.audioSessionId)?.apply { enabled = true } else null
        val pcm = ShortArray(512)
        val pre = ArrayDeque<FloatArray>()      // ~0,4 s de audio previo
        val cur = ArrayList<FloatArray>()        // frase en curso
        var curLen = 0; var sinceDraft = 0; var utt = 1; var active = false
        var silent = 0; var spokeSinceBreak = false
        fun snapshot(): FloatArray {
            val out = FloatArray(curLen); var o = 0
            for (c in cur) { c.copyInto(out, o); o += c.size }; return out
        }
        rec.startRecording()
        try {
            while (currentCoroutineContext().isActive) {
                val n = rec.read(pcm, 0, pcm.size)
                if (n <= 0) continue
                val f = FloatArray(n) { pcm[it] / 32768f }
                vad.acceptWaveform(f)
                val speaking = vad.isSpeechDetected()
                if (speaking && !active) {
                    active = true; cur.clear(); curLen = 0; sinceDraft = 0
                    pre.forEach { cur += it; curLen += it.size }
                }
                if (active) { cur += f; curLen += f.size; sinceDraft += f.size }
                pre.addLast(f); if (pre.size > 12) pre.removeFirst()
                var emitted = false
                while (!vad.empty()) { finals.add(utt to vad.front().samples); vad.pop(); utt++; emitted = true }
                if (emitted) { active = false; cur.clear(); curLen = 0; spokeSinceBreak = true; silent = 0; wake() }
                if (speaking) silent = 0 else silent += n
                if (!speaking && !active && spokeSinceBreak && silent >= 16000 * 5 / 2) {  // 2,5 s callado
                    finals.add(utt to FloatArray(0)); spokeSinceBreak = false; wake()
                }
                else if (active && sinceDraft >= 8000 && curLen >= 8000) {
                    sinceDraft = 0; partial.set(utt to snapshot()); wake()
                }
            }
        } finally {
            ns?.release(); agc?.release(); rec.stop(); rec.release()
            vad.flush(); while (!vad.empty()) { finals.add(utt to vad.front().samples); vad.pop(); utt++ }
            wake(); vad.release()
        }
    }

    // ---------- Traducción y pantalla ----------
    // Párrafo en curso: las frases terminadas se traducen una vez y se quedan fijas;
    // solo se rehace la parte que aún se está diciendo.
    private class Frozen(val src: String) { var out: String? = null }
    private var paraId = 0
    private var finalsText = ""          // texto ya confirmado (frases cerradas por el VAD)
    private var frozenLen = 0            // caracteres de finalsText ya traducidos y fijados
    private val frozen = ArrayList<Frozen>()
    private var hyp = ""; private var prevHyp = ""; private var stableHyp = ""
    private var tailOut = ""; private var tailSeq = 0
    private var paraClosed = false

    private fun resetPara() {
        paraId++; finalsText = ""; frozenLen = 0; frozen.clear()
        hyp = ""; prevHyp = ""; stableHyp = ""; tailOut = ""; tailSeq++
    }

    /** Traduce detectando el idioma si el modo es automático. */
    private fun translateText(text: String, md: Mode, cb: (String) -> Unit) {
        val go = { lang: String ->
            val key = "$lang>${md.tgt}"
            when {
                lang == md.tgt -> cb(text)
                key in translatorReady -> translators.getValue(key).translate(text)
                    .addOnSuccessListener(cb).addOnFailureListener { cb(text) }
                else -> cb(text)
            }
        }
        if (md.src != "auto") go(md.src)
        else langId.identifyLanguage(text)
            .addOnSuccessListener { c -> go(if (c == "en" || c == "es") c else "fr") }
            .addOnFailureListener { go("fr") }
    }

    private fun startIfClosed() {
        if (!paraClosed) return
        paraClosed = false
        val out = frozen.joinToString(" ") { it.out ?: "" }.trim()
        val src = finalsText.trim()
        if (out.isNotEmpty()) addHistory(out, src)
        resetPara()
    }

    private fun onPartial(text: String, md: Mode) {
        if (text.isEmpty()) return
        startIfClosed()
        // Palabras que coinciden con el borrador anterior = estables
        val a = prevHyp.split(" "); val b = text.split(" ")
        var k = 0; while (k < a.size && k < b.size && a[k] == b[k]) k++
        stableHyp = b.take(k).joinToString(" ")
        prevHyp = text; hyp = text
        updatePara(md)
    }

    private fun onFinal(text: String, md: Mode) {
        prevHyp = ""; hyp = ""; stableHyp = ""
        if (text.isEmpty()) { render(); return }
        startIfClosed()
        finalsText = (finalsText + " " + text).trim()
        freezeSentences(md, all = false)
        if (frozenLen == finalsText.length && finalsText.length > 500) { closePara(md); return }  // párrafo muy largo
        updatePara(md)
    }

    private fun closePara(md: Mode) {
        if (paraClosed || finalsText.isEmpty()) return
        freezeSentences(md, all = true)
        tailOut = ""; tailSeq++; hyp = ""; stableHyp = ""
        paraClosed = true
        render()
    }

    /** Fija las frases completas (con punto) del texto confirmado. Con all=true fija también el resto. */
    private fun freezeSentences(md: Mode, all: Boolean) {
        val rest = finalsText.substring(frozenLen)
        val re = Regex("""[^.!?…]*[.!?…]+["»)]*\s*""")
        var used = 0
        for (m in re.findAll(rest)) { if (m.range.first != used) break; used = m.range.last + 1 }
        if (all || rest.length - used > 160) used = rest.length  // sin puntos pero ya muy largo
        if (used == 0) return
        rest.substring(0, used).trim().takeIf { it.isNotEmpty() }?.let { piece ->
            val fz = Frozen(piece); frozen += fz; val pid = paraId
            translateText(piece, md) { out ->
                if (pid != paraId) return@translateText
                fz.out = out; render()
                if (md.speak) tts?.speak(out, TextToSpeech.QUEUE_ADD, null, null)
            }
        }
        frozenLen += used
    }

    private fun updatePara(md: Mode) {
        val tail = (finalsText.substring(frozenLen) + " " + hyp).trim()
        val seq = ++tailSeq; val pid = paraId
        if (tail.isEmpty()) { tailOut = ""; render(); return }
        translateText(tail, md) { out -> if (seq == tailSeq && pid == paraId) { tailOut = out; render() } }
        render()
    }

    private fun render() {
        val fixed = frozen.joinToString(" ") { it.out ?: "…" }.trim()
        val outSb = SpannableStringBuilder(fixed)
        if (tailOut.isNotEmpty()) {
            if (outSb.isNotEmpty()) outSb.append(" ")
            val st = outSb.length; outSb.append(tailOut)
            outSb.setSpan(ForegroundColorSpan(Color.rgb(170, 170, 180)), st, outSb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        liveOut.setTextColor(TEXT); liveOut.text = outSb
        val srcSb = SpannableStringBuilder((finalsText + " " + stableHyp).trim())
        val unstable = hyp.removePrefix(stableHyp).trim()
        if (unstable.isNotEmpty()) {
            if (srcSb.isNotEmpty()) srcSb.append(" ")
            val st = srcSb.length; srcSb.append(unstable)
            srcSb.setSpan(ForegroundColorSpan(Color.rgb(95, 95, 102)), st, srcSb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        liveIn.text = srcSb
        toBottom()
    }

    /** Lleva cada zona al final para que se vea siempre lo más reciente. */
    private fun toBottom() {
        outScroll.post { outScroll.smoothScrollTo(0, maxOf(0, liveOut.height - outScroll.height)) }
        inScroll.post { inScroll.smoothScrollTo(0, maxOf(0, liveIn.height - inScroll.height)) }
    }

    private fun addHistory(out: String, src: String) {
        val item = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(0, dp(10), 0, dp(10)) }
        item.addView(TextView(this).apply { text = out; textSize = 17f; setTextColor(Color.rgb(225, 225, 230)) })
        item.addView(TextView(this).apply { text = src; textSize = 13f; setTextColor(DIM); setPadding(0, dp(2), 0, 0) })
        history.addView(item, 0)
        history.addView(View(this).apply { setBackgroundColor(CARD) }, 1, ViewGroup.LayoutParams(-1, dp(1)))
        while (history.childCount > 60) history.removeViewAt(history.childCount - 1)
    }

    override fun onDestroy() {
        listenJob?.cancel(); scope.cancel(); recognizer?.release()
        translators.values.forEach { it.close() }; langId.close(); tts?.shutdown()
        super.onDestroy()
    }
}

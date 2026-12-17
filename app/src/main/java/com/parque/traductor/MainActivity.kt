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
    private lateinit var history: LinearLayout
    private lateinit var mic: TextView
    private lateinit var status: TextView
    private var dialogStatus: TextView? = null
    private var dialogRefresh: (() -> Unit)? = null

    // Reconocimiento
    private var recognizer: OfflineRecognizer? = null
    private var loadedKey: String? = null
    private var listenJob: Job? = null
    private var downloading = false
    private var speedText = ""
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
            text = "Traductor"; textSize = 24f; setTextColor(TEXT); setTypeface(null, Typeface.BOLD)
        }, LinearLayout.LayoutParams(0, -2, 1f))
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
            setPadding(dp(18), dp(18), dp(18), dp(18)); minimumHeight = dp(170)
        }
        liveOut = TextView(this).apply { textSize = 28f; setTextColor(TEXT); setTypeface(null, Typeface.BOLD) }
        liveIn = TextView(this).apply { textSize = 15f; setTextColor(DIM); setPadding(0, dp(8), 0, 0) }
        card.addView(liveOut); card.addView(liveIn)
        col.addView(card)

        // Historial
        history = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(4), dp(8), dp(4), 0) }
        col.addView(ScrollView(this).apply { addView(history) }, LinearLayout.LayoutParams(-1, 0, 1f))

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
            else -> "Listo · ${model().label.substringBefore(" ·")} · sin internet"
        }
        dialogRefresh?.invoke()
    }

    private fun needed(m: Mode) = if (m.src == "auto") setOf("fr>es", "en>es") else setOf("${m.src}>${m.tgt}")

    // ---------- Ajustes (modelos) ----------
    private fun openSettings() {
        val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(8), dp(20), dp(8)) }
        box.addView(TextView(this).apply {
            text = "Modelo de voz"; textSize = 13f; setTextColor(DIM); setPadding(0, 0, 0, dp(6))
        })
        val list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        box.addView(list)
        val action = Button(this)
        box.addView(action)
        val st = TextView(this).apply { textSize = 13f; setTextColor(DIM); setPadding(0, dp(8), 0, 0) }
        box.addView(st); dialogStatus = st
        box.addView(TextView(this).apply {
            textSize = 12f; setTextColor(DIM); setPadding(0, dp(14), 0, 0)
            text = "Velocidad: por debajo de 0,5× el modelo va sobrado en este móvil; por encima de 1× se retrasa.\n\n" +
                "Voz en francés sin internet: Ajustes de Android › Idioma › Salida de texto a voz › instala Français (France)."
        })

        var view = modelIdx  // modelo que estás mirando (no tiene por qué ser el que se usa)
        val use = Button(this).apply { text = "Usar este modelo" }
        box.addView(use, 2)
        lateinit var render: () -> Unit
        render = {
            list.removeAllViews()
            MODELS.forEachIndexed { i, m ->
                val sel = i == view
                val ok = isDownloaded(root, m)
                val tags = listOfNotNull(if (i == modelIdx && ok) "★ En uso" else null, if (ok) "✓ Descargado" else "No descargado")
                list.addView(TextView(this).apply {
                    text = m.label + "\n" + tags.joinToString("   ")
                    textSize = 15f; setTextColor(if (sel) TEXT else DIM)
                    setPadding(dp(12), dp(10), dp(12), dp(10))
                    background = if (sel) round(ACCENT, 12) else null
                    setOnClickListener { view = i; render() }
                })
            }
            val ok = isDownloaded(root, MODELS[view])
            val idle = !downloading && listenJob == null
            use.isEnabled = idle && ok && view != modelIdx
            use.text = if (ok && view == modelIdx) "★ Este es el que se usa" else if (ok) "Usar este modelo" else "Descárgalo para poder usarlo"
            action.text = if (ok) "Borrar este modelo" else "Descargar este modelo"
            action.isEnabled = idle
            if (!downloading) st.text = buildString {
                if (speedText.isNotEmpty()) append("Última velocidad medida: $speedText\n")
                append("Traductores listos: ${translatorReady.size}/3")
            }
        }
        use.setOnClickListener { modelIdx = view; refresh() }
        action.setOnClickListener { downloadOrDelete(MODELS[view]) }
        dialogRefresh = render; render()
        AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
            .setTitle("Ajustes").setView(ScrollView(this).apply { addView(box) })
            .setPositiveButton("Cerrar", null)
            .setOnDismissListener { dialogRefresh = null; dialogStatus = null }
            .show()
    }

    private fun downloadOrDelete(m: AsrModel) {
        if (isDownloaded(root, m)) {
            if (loadedKey?.startsWith(m.id + "/") == true) { recognizer?.release(); recognizer = null; loadedKey = null }
            modelDir(root, m).deleteRecursively(); refresh(); return
        }
        downloading = true; refresh()
        scope.launch {
            val say = { t: String -> scope.launch { dialogStatus?.text = t; status.text = t } }
            try {
                withContext(Dispatchers.IO) {
                    if (!vadFile.exists()) download(VAD_URL, vadFile) { _, _ -> }
                    val arc = File(root, m.archive + ".tar.bz2")
                    download("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${m.archive}.tar.bz2", arc) { d, t ->
                        say("Descargando ${d / 1_000_000} de ${if (t > 0) t / 1_000_000 else "?"} MB…")
                    }
                    say("Descomprimiendo… (un par de minutos)")
                    extractTarBz2(arc, root); arc.delete()
                    File(modelDir(root, m), ".ok").createNewFile()
                }
                if (!isDownloaded(root, model())) modelIdx = MODELS.indexOf(m)  // si no había ninguno en uso, usa este
            } catch (e: Exception) { say("Error: ${e.message}") }
            downloading = false; refresh()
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
            status.text = "Cargando modelo…"
            val rec = withContext(Dispatchers.Default) {
                val key = m.id + "/" + md.asr
                if (loadedKey != key) { recognizer?.release(); recognizer = buildRecognizer(root, m, 4, md.asr); loadedKey = key }
                recognizer!!
            }
            status.text = "Escuchando…"
            val wake = Channel<Unit>(Channel.CONFLATED)
            fun decode(samples: FloatArray): String {
                val st = rec.createStream(); st.acceptWaveform(samples, 16000); rec.decode(st)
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
                        calc += (System.nanoTime() - a) / 1e9; audio += f.second.size / 16000.0
                        lastFinal.set(f.first)
                        withContext(Dispatchers.Main) {
                            speedText = "%.2f×".format(calc / audio); onFinal(text, md)
                        }
                        continue
                    }
                    val p = partial.getAndSet(null) ?: break
                    if (p.first <= lastFinal.get()) continue
                    val text = decode(p.second)
                    withContext(Dispatchers.Main) { if (p.first > lastFinal.get()) onPartial(text, md) }
                }
            }
            withContext(Dispatchers.IO) { capture { wake.trySend(Unit) } }
            wake.trySend(Unit); delay(300); wake.close(); worker.join()
            closePara(md)
        }
        listenJob = job
        job.invokeOnCompletion { scope.launch { if (listenJob === job) listenJob = null; refresh() } }
    }

    /** Micro → VAD. Mientras alguien habla, cada 0,5 s manda un borrador; al cerrar la frase, la versión final. */
    private suspend fun capture(wake: () -> Unit) {
        val vad = buildVad(vadFile, 12f)
        val minBuf = AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        @Suppress("MissingPermission")
        val rec = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, 16000,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, 16000))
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
            rec.stop(); rec.release()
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

package com.parque.traductor

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.widget.*
import com.google.mlkit.common.model.DownloadConditions
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.TranslatorOptions
import android.speech.tts.TextToSpeech
import com.google.mlkit.nl.languageid.LanguageIdentification
import java.util.Locale
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import android.speech.tts.TextToSpeech
import com.google.mlkit.nl.languageid.LanguageIdentification
import java.util.Locale
import com.k2fsa.sherpa.onnx.Vad
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import java.io.File

class MainActivity : Activity() {
    private val scope = MainScope()
    private val root by lazy { File(filesDir, "models").apply { mkdirs() } }
    private val vadFile by lazy { File(root, "silero_vad.onnx") }
    /** Modos: idioma para el reconocimiento ("" = Whisper detecta), origen ("auto" = detectar), destino */
    data class Mode(val label: String, val asr: String, val src: String, val tgt: String, val speak: Boolean)
    private val modes = listOf(
        Mode("Oigo francés → español", "fr", "fr", "es", false),
        Mode("Oigo inglés → español", "en", "en", "es", false),
        Mode("Automático (francés o inglés) → español", "", "auto", "es", false),
        Mode("Yo hablo español → francés (con voz)", "es", "es", "fr", true),
    )
    private fun client(src: String, tgt: String) = Translation.getClient(TranslatorOptions.Builder()
        .setSourceLanguage(src).setTargetLanguage(tgt).build())
    private val translators = mapOf(
        "fr>es" to client(TranslateLanguage.FRENCH, TranslateLanguage.SPANISH),
        "en>es" to client(TranslateLanguage.ENGLISH, TranslateLanguage.SPANISH),
        "es>fr" to client(TranslateLanguage.SPANISH, TranslateLanguage.FRENCH),
    )
    private val translatorReady = mutableSetOf<String>()
    private val langId by lazy { LanguageIdentification.getClient() }
    private var tts: TextToSpeech? = null
    private lateinit var langSpinner: Spinner
    private fun mode() = modes[langSpinner.selectedItemPosition]

    private lateinit var spinner: Spinner
    private lateinit var btnDownload: Button
    private lateinit var btnStart: Button
    private lateinit var status: TextView
    private lateinit var stats: TextView
    private lateinit var esNow: TextView
    private lateinit var frNow: TextView
    private lateinit var history: LinearLayout

    private var recognizer: OfflineRecognizer? = null
    private var loadedId: String? = null
    private var listenJob: Job? = null
    private var totalAudio = 0.0
    private var totalDecode = 0.0

    override fun onCreate(s: Bundle?) {
        super.onCreate(s)
        buildUi()
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED)
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
        tts = TextToSpeech(this) { if (it == TextToSpeech.SUCCESS) tts?.language = Locale.FRENCH }
        translators.forEach { (code, t) ->
            t.downloadModelIfNeeded(DownloadConditions.Builder().build())
                .addOnSuccessListener { translatorReady += code; refresh() }
                .addOnFailureListener { status.text = "Traductor ${code.uppercase()} no descargado (necesita internet la 1ª vez)" }
        }
        refresh()
    }

    private fun buildUi() {
        val pad = (16 * resources.displayMetrics.density).toInt()
        val col = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(pad, pad, pad, pad) }
        spinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, MODELS.map { it.label })
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, i: Int, id: Long) = refresh()
                override fun onNothingSelected(p: AdapterView<*>?) {}
            }
        }
        langSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, modes.map { it.label })
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, i: Int, id: Long) = refresh()
                override fun onNothingSelected(p: AdapterView<*>?) {}
            }
        }
        val row = LinearLayout(this)
        btnDownload = Button(this).apply { setOnClickListener { downloadOrDelete() } }
        btnStart = Button(this).apply { text = "▶ Escuchar"; setOnClickListener { toggle() } }
        row.addView(btnDownload, LinearLayout.LayoutParams(0, -2, 1f))
        row.addView(btnStart, LinearLayout.LayoutParams(0, -2, 1f))
        status = TextView(this).apply { textSize = 13f }
        stats = TextView(this).apply { textSize = 13f; setTextColor(Color.rgb(120, 200, 255)) }
        esNow = TextView(this).apply { textSize = 30f; setTypeface(null, Typeface.BOLD); setTextColor(Color.WHITE) }
        frNow = TextView(this).apply { textSize = 16f; setTextColor(Color.GRAY) }
        history = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val scroll = ScrollView(this).apply { addView(history) }
        listOf(langSpinner, spinner, row, status, stats).forEach { col.addView(it) }
        col.addView(View(this), LinearLayout.LayoutParams(-1, pad))
        col.addView(esNow); col.addView(frNow)
        col.addView(TextView(this).apply { text = "\nHistorial"; textSize = 13f; gravity = Gravity.START })
        col.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        setContentView(col)
    }

    private fun current() = MODELS[spinner.selectedItemPosition]

    private fun refresh() {
        val m = current()
        val ok = isDownloaded(root, m)
        btnDownload.text = if (ok) "🗑 Borrar modelo" else "⬇ Descargar"
        btnStart.isEnabled = ok && vadFile.exists()
        if (listenJob == null) status.text = buildString {
            append(if (ok) "Modelo listo (offline)." else "Descarga el modelo con wifi antes del viaje.")
            val need = needed(mode())
            append(if (translatorReady.containsAll(need)) "  Traductor listo." else "  Traductor pendiente (abre con wifi).")
        }
    }

    private fun needed(md: Mode) = if (md.src == "auto") setOf("fr>es", "en>es") else setOf("${md.src}>${md.tgt}")

    private fun downloadOrDelete() {
        val m = current()
        if (isDownloaded(root, m)) {
            if (loadedId?.startsWith(m.id + "/") == true) { recognizer?.release(); recognizer = null; loadedId = null }
            modelDir(root, m).deleteRecursively(); refresh(); return
        }
        btnDownload.isEnabled = false; spinner.isEnabled = false
        scope.launch {
            try {
                withContext(Dispatchers.IO) {
                    if (!vadFile.exists()) download(VAD_URL, vadFile) { _, _ -> }
                    val arc = File(root, m.archive + ".tar.bz2")
                    download("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${m.archive}.tar.bz2", arc) { d, t ->
                        scope.launch { status.text = "Descargando ${d / 1_000_000} / ${if (t > 0) t / 1_000_000 else "?"} MB" }
                    }
                    scope.launch { status.text = "Descomprimiendo… (puede tardar un par de minutos)" }
                    extractTarBz2(arc, root); arc.delete()
                    File(modelDir(root, m), ".ok").createNewFile()
                }
            } catch (e: Exception) { status.text = "Error: ${e.message}" }
            btnDownload.isEnabled = true; spinner.isEnabled = true; refresh()
        }
    }

    private fun toggle() { if (listenJob != null) stop() else start() }

    private fun stop() {
        listenJob?.cancel(); listenJob = null
        btnStart.text = "▶ Escuchar"; spinner.isEnabled = true; langSpinner.isEnabled = true; btnDownload.isEnabled = true; refresh()
    }

    private fun start() {
        val m = current(); val md = mode(); val lg = md.asr
        btnStart.text = "■ Parar"; spinner.isEnabled = false; langSpinner.isEnabled = false; btnDownload.isEnabled = false
        totalAudio = 0.0; totalDecode = 0.0; stats.text = ""
        listenJob = scope.launch {
            status.text = "Cargando ${m.label}…"
            val t0 = System.nanoTime()
            val rec = withContext(Dispatchers.Default) {
                val key = m.id + "/" + lg  // Whisper fija el idioma al cargar
                if (loadedId != key) { recognizer?.release(); recognizer = buildRecognizer(root, m, 4, lg); loadedId = key }
                recognizer!!
            }
            status.text = "Escuchando con ${m.label} (cargado en ${"%.1f".format((System.nanoTime() - t0) / 1e9)} s)"
            val segments = Channel<FloatArray>(Channel.UNLIMITED)
            val decoder = launch(Dispatchers.Default) {
                for (seg in segments) {
                    val a = System.nanoTime()
                    val st = rec.createStream()
                    st.acceptWaveform(seg, 16000)
                    rec.decode(st)
                    val text = rec.getResult(st).text.trim()
                    st.release()
                    val dec = (System.nanoTime() - a) / 1e9
                    val dur = seg.size / 16000.0
                    withContext(Dispatchers.Main) { onText(text, dur, dec, md) }
                }
            }
            withContext(Dispatchers.IO) { capture(segments) }
            segments.close(); decoder.join()
        }
    }

    /** Captura el micro y corta frases con el VAD (máx. 6 s por trozo para no ir con retraso). */
    private suspend fun capture(out: Channel<FloatArray>) {
        val vad: Vad = buildVad(vadFile, 6f)
        val minBuf = AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        @Suppress("MissingPermission")
        val rec = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, 16000,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, 16000))
        val pcm = ShortArray(512)
        rec.startRecording()
        try {
            while (currentCoroutineContext().isActive) {
                val n = rec.read(pcm, 0, pcm.size)
                if (n <= 0) continue
                vad.acceptWaveform(FloatArray(n) { pcm[it] / 32768f })
                while (!vad.empty()) { out.trySend(vad.front().samples); vad.pop() }
            }
        } finally {
            rec.stop(); rec.release()
            vad.flush(); while (!vad.empty()) { out.trySend(vad.front().samples); vad.pop() }
            vad.release()
        }
    }

    private fun onText(fr: String, dur: Double, dec: Double, md: Mode) {
        totalAudio += dur; totalDecode += dec
        stats.text = "Último trozo: ${"%.1f".format(dur)} s de audio → ${"%.2f".format(dec)} s de cálculo  ·  " +
            "Velocidad media: ${"%.2f".format(totalDecode / totalAudio)}× (menos de 0,5 = va sobrado)"
        if (fr.isEmpty()) return
        frNow.text = fr
        val add = { out: String, src: String ->
            esNow.text = out
            history.addView(TextView(this).apply {
                text = "$out\n   ↳ [${src.uppercase()}] $fr"; textSize = 15f; setPadding(0, 12, 0, 12)
            }, 0)
            if (md.speak) tts?.speak(out, TextToSpeech.QUEUE_ADD, null, null)
        }
        val translate = { src: String ->
            val key = "$src>${md.tgt}"
            when {
                src == md.tgt -> add(fr, src)  // ya está en el idioma destino
                key in translatorReady -> translators.getValue(key).translate(fr)
                    .addOnSuccessListener { add(it, src) }.addOnFailureListener { add("(sin traducción) $fr", src) }
                else -> add("(traductor no listo) $fr", src)
            }
        }
        if (md.src != "auto") translate(md.src)
        else langId.identifyLanguage(fr)
            .addOnSuccessListener { code -> translate(if (code == "en" || code == "es") code else "fr") }
            .addOnFailureListener { translate("fr") }
    }

    override fun onDestroy() {
        listenJob?.cancel(); scope.cancel(); recognizer?.release(); translators.values.forEach { it.close() }; langId.close(); tts?.shutdown(); super.onDestroy()
    }
}

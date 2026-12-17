package com.parque.traductor

import com.k2fsa.sherpa.onnx.*
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

private const val BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"

data class AsrModel(
    val id: String, val name: String, val size: String, val tag: String,
    val archive: String, val kind: String, val info: String,
) { val label get() = "$name · $size" }

private const val WHISPER_NOTE = "\n\nCómo funciona: Whisper (OpenAI) está entrenado con unas 680.000 horas de audio en 99 idiomas. " +
    "Procesa el audio en ventanas de hasta 30 segundos, así que incluso un trozo corto cuesta bastante cálculo. " +
    "Con música o silencio a veces se inventa frases (\"alucinaciones\"). Pone puntuación y mayúsculas. Licencia MIT."

/** Modelos a comparar. Todos funcionan sin internet una vez descargados. */
val MODELS = listOf(
    AsrModel("parakeet", "Parakeet TDT v3", "640 MB", "Muy rápido · recomendado",
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", "transducer",
        "Modelo de NVIDIA de 600 millones de parámetros (versión int8). Reconoce 25 idiomas europeos, " +
        "entre ellos francés, inglés y español, y detecta el idioma solo, por lo que ignora el idioma elegido arriba. " +
        "Usa una arquitectura transductor (TDT) que salta los tramos sin voz, por eso es mucho más rápido que Whisper " +
        "con una precisión parecida o mejor en idiomas europeos. Pone puntuación y mayúsculas. Licencia CC-BY-4.0."),
    AsrModel("w-tiny", "Whisper tiny", "100 MB", "Muy rápido · poco preciso",
        "sherpa-onnx-whisper-tiny", "whisper",
        "El Whisper más pequeño: 39 millones de parámetros. Va rápido en cualquier móvil pero comete bastantes errores, " +
        "sobre todo con ruido o acentos." + WHISPER_NOTE),
    AsrModel("w-base", "Whisper base", "150 MB", "Rápido · precisión justa",
        "sherpa-onnx-whisper-base", "whisper",
        "74 millones de parámetros. Algo mejor que tiny, sigue fallando con ruido de fondo." + WHISPER_NOTE),
    AsrModel("w-small", "Whisper small", "360 MB", "Equilibrado",
        "sherpa-onnx-whisper-small", "whisper",
        "244 millones de parámetros. Buen equilibrio entre precisión y velocidad para francés; " +
        "es el Whisper más grande que suele ir fluido en un móvil de gama media." + WHISPER_NOTE),
    AsrModel("w-medium", "Whisper medium", "950 MB", "Preciso · lento",
        "sherpa-onnx-whisper-medium", "whisper",
        "769 millones de parámetros. Bastante más preciso que small, pero en un móvil suele ir con retraso." + WHISPER_NOTE),
    AsrModel("w-turbo", "Whisper large-v3-turbo", "1 GB", "El más preciso · muy lento",
        "sherpa-onnx-whisper-turbo", "whisper",
        "809 millones de parámetros: el codificador de large-v3 con un decodificador reducido a 4 capas. " +
        "La mejor precisión de Whisper, pero muy exigente para un móvil." + WHISPER_NOTE),
)

/** Métricas medidas en este móvil, guardadas por modelo. */
class Stats(
    var loads: Int = 0, var lastLoad: Double = 0.0,
    var finals: Int = 0, var audio: Double = 0.0, var calc: Double = 0.0,
    var best: Double = 0.0, var worst: Double = 0.0,
    var drafts: Int = 0, var draftCalc: Double = 0.0, var lastUsed: Long = 0,
) {
    val rtf get() = if (audio > 0) calc / audio else 0.0
    fun addFinal(a: Double, c: Double) {
        val r = c / a; finals++; audio += a; calc += c
        if (best == 0.0 || r < best) best = r; if (r > worst) worst = r
    }
    fun save() = listOf(loads, lastLoad, finals, audio, calc, best, worst, drafts, draftCalc, lastUsed).joinToString(";")
    companion object {
        fun load(s: String?): Stats {
            val v = s?.split(";") ?: return Stats()
            if (v.size < 10) return Stats()
            return Stats(v[0].toInt(), v[1].toDouble(), v[2].toInt(), v[3].toDouble(), v[4].toDouble(),
                v[5].toDouble(), v[6].toDouble(), v[7].toInt(), v[8].toDouble(), v[9].toLong())
        }
    }
}

const val VAD_URL = BASE + "silero_vad.onnx"

fun modelDir(root: File, m: AsrModel) = File(root, m.archive)
fun isDownloaded(root: File, m: AsrModel) = File(modelDir(root, m), ".ok").exists()

fun download(url: String, dest: File, progress: (Long, Long) -> Unit) {
    var u = URL(url)
    var conn: HttpURLConnection
    while (true) { // seguir redirecciones de GitHub
        conn = u.openConnection() as HttpURLConnection
        conn.instanceFollowRedirects = false
        conn.connectTimeout = 20000; conn.readTimeout = 60000
        val code = conn.responseCode
        if (code in 300..399) { u = URL(u, conn.getHeaderField("Location")); conn.disconnect(); continue }
        if (code != 200) throw RuntimeException("HTTP $code en $url")
        break
    }
    val total = conn.contentLengthLong
    val tmp = File(dest.path + ".part")
    conn.inputStream.use { inp -> tmp.outputStream().use { out ->
        val buf = ByteArray(1 shl 16); var done = 0L; var n: Int; var last = 0L
        while (inp.read(buf).also { n = it } > 0) {
            out.write(buf, 0, n); done += n
            if (done - last > 2_000_000) { progress(done, total); last = done }
        }
    } }
    tmp.renameTo(dest)
}

fun extractTarBz2(archive: File, root: File) {
    TarArchiveInputStream(BZip2CompressorInputStream(archive.inputStream().buffered())).use { tar ->
        while (true) {
            val e = tar.nextEntry ?: break
            val f = File(root, e.name)
            if (!f.canonicalPath.startsWith(root.canonicalPath)) continue
            if (e.isDirectory) { f.mkdirs(); continue }
            f.parentFile?.mkdirs()
            // Solo nos interesan los ficheros necesarios (int8 + tokens)
            val n = f.name
            val needed = n.endsWith("tokens.txt") || n.endsWith(".int8.onnx")
            if (needed) f.outputStream().use { tar.copyTo(it) }
        }
    }
}

private fun find(dir: File, pred: (String) -> Boolean): String =
    dir.walk().firstOrNull { it.isFile && pred(it.name) }?.absolutePath
        ?: throw RuntimeException("Falta fichero en ${dir.name}")

fun buildRecognizer(root: File, m: AsrModel, threads: Int, lang: String): OfflineRecognizer {
    val dir = modelDir(root, m)
    val tokens = find(dir) { it.endsWith("tokens.txt") }
    val mc = if (m.kind == "whisper") OfflineModelConfig(
        whisper = OfflineWhisperModelConfig(
            encoder = find(dir) { it.contains("encoder") && it.endsWith(".int8.onnx") },
            decoder = find(dir) { it.contains("decoder") && it.endsWith(".int8.onnx") },
            language = lang, task = "transcribe",
        ),
        tokens = tokens, numThreads = threads, provider = "cpu",
    ) else OfflineModelConfig(
        transducer = OfflineTransducerModelConfig(
            encoder = find(dir) { it.startsWith("encoder") && it.endsWith(".int8.onnx") },
            decoder = find(dir) { it.startsWith("decoder") && it.endsWith(".int8.onnx") },
            joiner = find(dir) { it.startsWith("joiner") && it.endsWith(".int8.onnx") },
        ),
        tokens = tokens, numThreads = threads, provider = "cpu", modelType = "nemo_transducer",
    )
    return OfflineRecognizer(assetManager = null, config = OfflineRecognizerConfig(modelConfig = mc))
}

fun buildVad(vadFile: File, maxSeconds: Float, threshold: Float = 0.45f) = Vad(
    assetManager = null,
    config = VadModelConfig(
        sileroVadModelConfig = SileroVadModelConfig(
            model = vadFile.absolutePath, threshold = threshold,
            minSilenceDuration = 0.6f, minSpeechDuration = 0.25f,
            windowSize = 512, maxSpeechDuration = maxSeconds,
        ),
        sampleRate = 16000, numThreads = 1,
    ),
)

// ---------- Micrófono y limpieza de ruido ----------
data class Denoise(val label: String, val file: String, val desc: String)
val DENOISERS = listOf(
    Denoise("Ninguna", "", "El audio va tal cual al reconocimiento."),
    Denoise("GTCRN", "gtcrn_simple.onnx", "Red muy ligera (~0,5 MB). Quita ruido de fondo constante gastando muy poco."),
    Denoise("DPDFNet", "dpdfnet_baseline.onnx", "Basada en DeepFilterNet. Limpia mejor, sobre todo ruido variable, y gasta algo más."),
)
const val DENOISE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/"

fun buildDenoiser(file: File, kind: Int): OfflineSpeechDenoiser = OfflineSpeechDenoiser(
    assetManager = null,
    config = OfflineSpeechDenoiserConfig(model = OfflineSpeechDenoiserModelConfig(
        gtcrn = if (kind == 1) OfflineSpeechDenoiserGtcrnModelConfig(model = file.absolutePath) else OfflineSpeechDenoiserGtcrnModelConfig(),
        dpdfnet = if (kind == 2) OfflineSpeechDenoiserDpdfNetModelConfig(model = file.absolutePath) else OfflineSpeechDenoiserDpdfNetModelConfig(),
        numThreads = 2,
    )),
)

/** Limpia un trozo de audio y lo devuelve a 16 kHz. */
fun denoise(d: OfflineSpeechDenoiser, x: FloatArray): FloatArray {
    val out = d.run(x, 16000)
    if (out.sampleRate == 16000) return out.samples
    val r = out.sampleRate / 16000.0; val n = (out.samples.size / r).toInt()
    return FloatArray(n) { i ->
        val p = i * r; val j = p.toInt(); val f = (p - j).toFloat()
        val a = out.samples[minOf(j, out.samples.size - 1)]; val b = out.samples[minOf(j + 1, out.samples.size - 1)]
        a + (b - a) * f
    }
}

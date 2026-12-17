package com.parque.traductor

import com.k2fsa.sherpa.onnx.*
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

private const val BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"

data class AsrModel(val id: String, val label: String, val archive: String, val kind: String)

/** Modelos a comparar. Todos funcionan sin internet una vez descargados. */
val MODELS = listOf(
    AsrModel("parakeet", "Parakeet TDT v3 (NVIDIA) · ~640 MB · rápido", "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", "transducer"),
    AsrModel("w-small", "Whisper small · ~360 MB", "sherpa-onnx-whisper-small", "whisper"),
    AsrModel("w-base", "Whisper base · ~150 MB", "sherpa-onnx-whisper-base", "whisper"),
    AsrModel("w-tiny", "Whisper tiny · ~100 MB · muy rápido", "sherpa-onnx-whisper-tiny", "whisper"),
    AsrModel("w-medium", "Whisper medium · ~950 MB · lento", "sherpa-onnx-whisper-medium", "whisper"),
    AsrModel("w-turbo", "Whisper large-v3-turbo · ~1 GB · muy lento", "sherpa-onnx-whisper-turbo", "whisper"),
)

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

fun buildVad(vadFile: File, maxSeconds: Float) = Vad(
    assetManager = null,
    config = VadModelConfig(
        sileroVadModelConfig = SileroVadModelConfig(
            model = vadFile.absolutePath, threshold = 0.45f,
            minSilenceDuration = 0.35f, minSpeechDuration = 0.25f,
            windowSize = 512, maxSpeechDuration = maxSeconds,
        ),
        sampleRate = 16000, numThreads = 1,
    ),
)

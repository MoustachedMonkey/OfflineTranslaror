# OfflineTraductor (FR/EN ⇄ ES, sin internet)

App Android para subtítulos en español de lo que se oye en francés, todo dentro del móvil.

- **Voz → texto:** sherpa-onnx con 6 modelos a elegir (Parakeet v3, Whisper tiny/base/small/medium/turbo).
- **Modos** (selector de arriba):
  - Oigo francés → español
  - Oigo inglés → español
  - Automático: detecta francés o inglés en cada frase → español
  - Yo hablo español → francés, y el móvil lo dice en voz alta
- **Traducción:** ML Kit de Google (offline). **Voz en francés:** el motor de voz de Android.
- **Cortes de frase:** VAD Silero, trozos de 6 s como máximo.

## Uso
1. Con wifi: abre la app, elige un modelo y pulsa **Descargar**. Repite con los que quieras probar.
   La primera vez también se baja el traductores FR→ES, EN→ES y ES→FR (~30 MB cada uno).
2. Pulsa **Escuchar**. Arriba sale el español en grande y debajo el francés.
3. La línea azul indica la velocidad: por debajo de 0,5× va sobrado; por encima de 1× se va retrasando.

## Compilar
Cada push a `main` lanza GitHub Actions y publica `OfflineTraductor.apk` en *Releases*.

## Voz en francés sin internet
Ajustes de Android › Idioma › Salida de texto a voz › motor de Google › instala la voz **Français (France)**.

## Créditos y licencias
El código de esta app es MIT. Usa, sin incluirlos en el repositorio (se descargan aparte):
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0)
- Modelos [Whisper](https://github.com/openai/whisper) de OpenAI (MIT) y [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) de NVIDIA (CC-BY-4.0)
- [Silero VAD](https://github.com/snakers4/silero-vad) (MIT)
- Google ML Kit Translation y Language ID (términos de Google ML Kit)

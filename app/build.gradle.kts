plugins { id("com.android.application"); id("org.jetbrains.kotlin.android") }
android {
    namespace = "com.parque.traductor"
    compileSdk = 35
    defaultConfig {
        applicationId = "com.parque.traductor"
        minSdk = 26; targetSdk = 35
        versionCode = 10; versionName = "0.10"
        ndk { abiFilters += listOf("arm64-v8a") }
    }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
    packaging { jniLibs { useLegacyPackaging = true } }
}
dependencies {
    implementation(files("libs/sherpa-onnx.aar"))
    implementation("com.google.mlkit:translate:17.0.3")
    implementation("com.google.mlkit:language-id:17.0.6")
    implementation("org.apache.commons:commons-compress:1.27.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
}

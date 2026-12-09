#!/usr/bin/env bash
# Builds the Meetings Live APK with the plain SDK tools (no Gradle). Output: android/build/meetings-live.apk
set -euo pipefail
cd "$(dirname "$0")"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
BT="$SDK/build-tools/$(ls "$SDK/build-tools" | sort -V | tail -1)"
if [[ -f "$SDK/platforms/android-36/android.jar" ]]; then
  JAR="$SDK/platforms/android-36/android.jar"          # the target SDK
else
  JAR="$SDK/platforms/$(ls "$SDK/platforms" | sort -V | tail -1)/android.jar"
fi
KS="$HOME/.android/debug.keystore"
if [[ ! -f "$KS" ]]; then
  mkdir -p "$(dirname "$KS")"
  keytool -genkeypair -keystore "$KS" -storepass android -keypass android -alias androiddebugkey \
    -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null
fi

rm -rf build && mkdir -p build/res build/classes build/dex build/gen
"$BT/aapt2" compile --dir res -o build/res/
"$BT/aapt2" link -o build/base.apk -I "$JAR" --manifest AndroidManifest.xml build/res/*.flat --java build/gen
# Fail on compile errors (javac's exit code), but hide the bootclasspath warning about --release + android.jar.
javac --release 17 -Xlint:-options -encoding UTF-8 -classpath "$JAR" -d build/classes \
  $(find src build/gen -name '*.java')
"$BT/d8" --min-api 26 --lib "$JAR" --output build/dex $(find build/classes -name '*.class')
cp build/base.apk build/unsigned.apk
(cd build/dex && zip -q ../unsigned.apk classes.dex)
"$BT/zipalign" -f 4 build/unsigned.apk build/aligned.apk
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android \
  --out build/meetings-live.apk build/aligned.apk
echo "built android/build/meetings-live.apk ($(du -h build/meetings-live.apk | cut -f1); $(basename "$JAR" .jar) from $(basename "$(dirname "$JAR")"), build-tools $(basename "$BT"))"

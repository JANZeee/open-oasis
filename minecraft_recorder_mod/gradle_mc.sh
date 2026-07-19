#!/bin/sh
set -eu

MC_JAVA_HOME="$HOME/Library/Application Support/minecraft/runtime/java-runtime-epsilon/mac-os-arm64/java-runtime-epsilon/jre.bundle/Contents/Home"
if [ ! -x "$MC_JAVA_HOME/bin/java" ] || [ ! -x "$MC_JAVA_HOME/bin/javac" ]; then
  echo "Minecraft bundled Java 25 was not found at: $MC_JAVA_HOME" >&2
  exit 2
fi

export JAVA_HOME="$MC_JAVA_HOME"
export PATH="$JAVA_HOME/bin:$PATH"
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"
exec ./gradlew "$@"

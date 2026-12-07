#!/usr/bin/env bash
# Download the IWSLT'15 English-Vietnamese dataset (TED talks) and build vocabs.
#
# Primary source: Stanford NLP (https://nlp.stanford.edu/projects/nmt/).
# Fallback: GitHub mirror of the same files (github.com/stefan-it/nmt-en-vi),
# used when the Stanford server is unreachable.
#
# Usage: scripts/download_data.sh [OUT_DIR]   (default: data/iwslt15.en-vi)
set -euo pipefail

OUT_DIR="${1:-data/iwslt15.en-vi}"
STANFORD_URL="https://nlp.stanford.edu/projects/nmt/data/iwslt15.en-vi"
MIRROR_URL="https://github.com/stefan-it/nmt-en-vi/raw/master/data"
FILES="train.en train.vi tst2012.en tst2012.vi tst2013.en tst2013.vi"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT_DIR"

missing=""
for f in $FILES; do
    [ -s "$OUT_DIR/$f" ] || missing="$missing $f"
done

if [ -n "$missing" ]; then
    echo "Downloading IWSLT'15 en-vi from Stanford NLP..."
    for f in $missing; do
        if ! curl -fsSL --connect-timeout 10 -o "$OUT_DIR/$f.part" "$STANFORD_URL/$f"; then
            rm -f "$OUT_DIR/$f.part"
            echo "Stanford server unavailable, falling back to the GitHub mirror..."
            for archive in train-en-vi.tgz dev-2012-en-vi.tgz test-2013-en-vi.tgz; do
                curl -fsSL "$MIRROR_URL/$archive" | tar xzf - -C "$OUT_DIR"
            done
            break
        fi
        mv "$OUT_DIR/$f.part" "$OUT_DIR/$f"
    done
else
    echo "Data already present in $OUT_DIR, skipping download."
fi

for lang in vi en; do
    if [ ! -s "$OUT_DIR/vocab.$lang" ]; then
        python3 "$SCRIPT_DIR/build_vocab.py" "$OUT_DIR/train.$lang" "$OUT_DIR/vocab.$lang" --min-count 5
    fi
done

wc -l "$OUT_DIR"/*

"""Build a vocabulary file from a tokenized corpus.

Keeps tokens seen at least --min-count times, most frequent first, preceded
by the special tokens expected by dataset_utils.py (<unk>=0, <s>=1, </s>=2).
With --min-count 5 this reproduces the vocab sizes of the Stanford IWSLT'15
release (vi: 7709, en: 17191).

Usage: python3 scripts/build_vocab.py CORPUS VOCAB_OUT [--min-count N]
"""
import argparse
import collections
import io

SPECIALS = ['<unk>', '<s>', '</s>']


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('corpus')
    parser.add_argument('vocab_out')
    parser.add_argument('--min-count', type=int, default=5)
    args = parser.parse_args()

    counts = collections.Counter()
    with io.open(args.corpus, encoding='utf-8') as f:
        for line in f:
            counts.update(line.split())

    words = [w for w, c in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
             if c >= args.min_count and w not in SPECIALS]
    with io.open(args.vocab_out, 'w', encoding='utf-8') as f:
        for w in SPECIALS + words:
            f.write(w + '\n')
    print('%s: %d entries' % (args.vocab_out, len(SPECIALS) + len(words)))


if __name__ == '__main__':
    main()

"""The generated headers, compiled and run."""

import shutil
import subprocess
import sys

import numpy as np
import pytest

from markovonnx.archive import save_markov_archive
from markovonnx.c_export import _pack_key, export_hmm_c_header, export_markov_c_header
from markovonnx.hmm import HiddenMarkovModel
from markovonnx.markov import MarkovChain
from markovonnx.vocabulary import Vocabulary

CORPUS = [list("abcabcabd"), list("bbbcccaad"), list("abcbcdd")]


def chain(order=1, corpus=CORPUS, **kwargs) -> MarkovChain:
    vocab = Vocabulary()
    vocab.build_from_sequences(corpus)
    mc = MarkovChain(order=order, vocab=vocab, **kwargs)
    mc.fit(corpus)
    return mc


def compiler(name: str) -> str:
    if shutil.which(name) is None:
        pytest.skip(f"{name} not available")
    return name


def build(tmp_path, cc: str, source: str) -> str:
    path = tmp_path / ("sketch.cpp" if cc == "g++" else "sketch.c")
    path.write_text(source)
    exe = str(tmp_path / "sketch")
    result = subprocess.run([compiler(cc), "-O2", str(path), "-o", exe], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return exe


@pytest.mark.parametrize("cc", ["gcc", "g++"])
def test_progmem_markov_header_compiles_with_the_vocabulary(tmp_path, cc):
    export_markov_c_header(chain(order=2, backoff=True), str(tmp_path / "m.h"), progmem=True)
    exe = build(tmp_path, cc, """
#include <stdio.h>
#include "m.h"
int main(void) {
  puts(MARKOV_VOCAB[markov_sample_backoff(1, 0.5f)]);
  return 0;
}
""")
    subprocess.run([exe], check=True, capture_output=True)


@pytest.mark.parametrize("cc", ["gcc", "g++"])
def test_progmem_hmm_header_compiles_with_the_vocabularies(tmp_path, cc):
    vocab = Vocabulary()
    vocab.build_from_sequences([["a", "b"]])
    hmm = HiddenMarkovModel(n_states=2, obs_vocab=vocab)
    hmm.fit_supervised([["a", "b"]], [["X", "Y"]])
    export_hmm_c_header(hmm, str(tmp_path / "h.h"), progmem=True)
    exe = build(tmp_path, cc, """
#include <stdio.h>
#include "h.h"
int main(void) {
  float alpha[HMM_N_STATES];
  volatile int obs = 1;  /* a run-time index keeps the arrays in the object */
  hmm_forward_init(obs, alpha);
  printf("%s %s\\n", HMM_OBS_VOCAB[obs], HMM_STATE_VOCAB[hmm_best_state(alpha)]);
  return 0;
}
""")
    subprocess.run([exe], check=True, capture_output=True)


def test_order_5_does_not_fit_the_key(tmp_path):
    with pytest.raises(ValueError, match="max order 4"):
        export_markov_c_header(chain(order=5), str(tmp_path / "m.h"))
    export_markov_c_header(chain(order=4), str(tmp_path / "m.h"))


@pytest.mark.parametrize("quantize", [True, False])
@pytest.mark.parametrize("smoothing, kneser_ney", [(1.0, False), (1e-5, False), (1e-5, True)])
def test_c_samples_the_python_distribution(tmp_path, quantize, smoothing, kneser_ney):
    """501 words: every probability of a row is near the uint8 step."""
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(500)]
    corpus = [words] + [["w0", words[i]] for i in rng.zipf(1.5, 2000) % 500]
    mc = chain(corpus=corpus, smoothing=smoothing, kneser_ney=kneser_ney)
    assert mc.vocab.size == 501
    export_markov_c_header(mc, str(tmp_path / "m.h"), quantize=quantize)
    context = ["w0"]
    key = _pack_key(mc.vocab.encode(context), 1)
    draws = 200_000
    exe = build(tmp_path, "gcc", f"""
#include <stdio.h>
#include "m.h"
int main(void) {{
  static int seen[MARKOV_VOCAB_SIZE];
  for (int i = 0; i < {draws}; i++)
    seen[markov_sample(markov_lookup({key}ULL), (i + 0.5f) / {draws})]++;
  for (int i = 0; i < MARKOV_VOCAB_SIZE; i++) printf("%d\\n", seen[i]);
  return 0;
}}
""")
    out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
    sampled = np.array(out.split(), dtype=float) / draws
    expected = np.asarray(mc.predict_probs(context), dtype=float)
    # total variation distance
    assert 0.5 * np.abs(sampled - expected).sum() < 0.03


@pytest.mark.parametrize("kneser_ney", [False, True])
def test_archive_keeps_every_backoff_level(tmp_path, kneser_ney):
    mc = chain(order=3, backoff=True, kneser_ney=kneser_ney)
    path = str(tmp_path / "m.json")
    mc.save(path)
    loaded = MarkovChain.load(path)
    assert loaded._lower._lower.order == 1
    np.testing.assert_allclose(loaded._lower._lower.predict_probs(["a"]), mc._lower._lower.predict_probs(["a"]))


def test_old_file_with_one_lower_level_loads(tmp_path):
    mc = chain(order=2, backoff=True)
    path = tmp_path / "m.json"
    mc.save(str(path))
    loaded = MarkovChain.load(str(path))
    assert loaded._lower.order == 1
    assert loaded._lower._lower is None


def test_cli_exports_a_markov_archive(tmp_path):
    archive = str(tmp_path / "m.markov")
    save_markov_archive(chain(order=3, backoff=True), archive)
    header = tmp_path / "m.h"
    result = subprocess.run(
        [sys.executable, "-m", "markovonnx.cli", "export", archive, "-o", str(header)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "MARKOV_KEYS_1" in header.read_text(encoding="utf-8")

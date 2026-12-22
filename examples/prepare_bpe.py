"""Build one byte-level BPE corpus for all decoder runs. No MLX dependency.

python -m pip install tokenizers==0.22.2 datasets
python -m examples.prepare_bpe --out wiki32
python -m examples.prepare_bpe --train train.txt --valid valid.txt --out local32

For local HF shards install pyarrow and pass both .parquet paths instead of text.
Transfer manifest.json, tokenizer.json, train.bin and valid.bin. The two
UTF-8 source snapshots are retained for auditing. Never include validation
or test text in tokenizer training. Run preparation once outside timing.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-103-raw-v1"
VOCAB = 32768


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def source_lines(path, split, revision):
    if path and path.suffix==".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024,columns=["text"],use_threads=False):
            for line in batch.column(0).to_pylist():
                yield line.rstrip("\r\n")+"\n"
    elif path:
        with path.open("rb") as f:
            for line in f:
                yield line.decode("utf-8")
    else:
        from datasets import load_dataset
        rows = load_dataset(DATASET,CONFIG,split=split,revision=revision,streaming=True)
        for row in rows:
            line = row["text"]
            yield line if line.endswith("\n") else line+"\n"


def snapshot(path, lines, limit):
    with path.open("xb") as f:
        for line in lines:
            f.write(line.encode("utf-8"))
            if limit and f.tell() >= limit:
                break
        if f.tell() < 8192:
            raise ValueError(f"too little text in {path.name}")


def batches(path):
    with path.open("r",encoding="utf-8",newline="") as f:
        while lines := f.readlines(256*1024):
            yield lines


def build(a, root):
    import tokenizers as tk
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    source = dict(dataset="local",train=a.train.name,valid=a.valid.name) if a.train else dict(
        dataset=DATASET,config=CONFIG,revision=a.revision,train="train",valid="validation")
    if not a.train:
        import datasets
        source["datasets_version"] = datasets.__version__
    source.update(train_byte_limit=a.train_bytes, hf_rows="append LF only if missing")
    if a.train:
        if (a.train.suffix==".parquet") != (a.valid.suffix==".parquet"):
            raise ValueError("both inputs must be parquet or both text")
        hashes = [digest(a.train),digest(a.valid)]
        source.update(train_sha256=hashes[0],valid_sha256=hashes[1],hf_rows="preserve UTF-8 text")
        if a.train.suffix==".parquet":
            import pyarrow
            source.update(pyarrow_version=pyarrow.__version__,hf_rows="strip trailing CR/LF, append LF per row")
            if hashes == ["74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
                          "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"]:
                source.update(dataset=DATASET,config=CONFIG,revision=REVISION)
    for key, path, split in (("train",a.train,"train"),("valid",a.valid,"validation")):
        dest = root/(key+".txt")
        snapshot(dest,source_lines(path,split,a.revision),a.train_bytes if key=="train" else 0)
        print("source", key, dest.stat().st_size, digest(dest),flush=True)
    if digest(root/"train.txt") == digest(root/"valid.txt"):
        raise ValueError("train and validation are identical")
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(batches(root/"train.txt"), trainer=trainers.BpeTrainer(
        vocab_size=VOCAB, initial_alphabet=sorted(alphabet), min_frequency=1, show_progress=False))
    if tok.get_vocab_size()!=VOCAB or not set(alphabet).issubset(tok.get_vocab()):
        raise ValueError("corpus cannot train a complete 32768-piece BPE. Supply more training text.")
    tokenizer = root/"tokenizer.json"
    tok.save(str(tokenizer))
    manifest = dict(format="mx6-bpe-v1",dtype="<u2",vocab_size=VOCAB,source=source,
                    tokenizer_sha256=digest(tokenizer),tokenizers_version=tk.__version__,splits={})
    for key in ("train","valid"):
        text, binary = root/(key+".txt"),root/(key+".bin")
        with binary.open("xb") as out:
            for lines in batches(text):
                seqs = tok.encode_batch(lines,add_special_tokens=False)
                ids = [i for seq in seqs for i in seq.ids]
                if tok.decode(ids,skip_special_tokens=False) != "".join(lines):
                    raise ValueError(f"{key} BPE round-trip failed")
                out.write(np.asarray(ids,dtype="<u2").tobytes())
        manifest["splits"][key] = dict(bytes=text.stat().st_size, tokens=binary.stat().st_size//2,
            text_sha256=digest(text), sha256=digest(binary))
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--train",type=Path)
    p.add_argument("--valid",type=Path)
    p.add_argument("--revision",default=REVISION)
    p.add_argument("--train-bytes",type=int,default=20_000_000,help="finish the current line, 0 for all")
    a=p.parse_args()
    if (bool(a.train)!=bool(a.valid) or a.train_bytes<0 or a.out.exists()
            or (a.train and a.train.samefile(a.valid))):
        p.error("use a new output directory and supply both distinct source splits or neither")
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent,prefix=".bpe-") as tmp:
        manifest=build(a,Path(tmp))
        os.rename(tmp,a.out)
    print(json.dumps(manifest,sort_keys=True),flush=True)


if __name__=="__main__":
    main()

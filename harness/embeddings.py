"""离线中文语义检索。安装时校验模型，查询时不访问网络。"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
SOURCE = f"https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/{REVISION}"
FOLDER = Path(".harness/models/bge-small-zh-v1.5")
FILES = {
    "tokenizer.json": (439125, "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"),
    "onnx/model_quantized.onnx": (24010842, "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc"),
}


def ensure_files(download=False):
    for name, (size, digest) in FILES.items():
        path = FOLDER / name
        if path.is_file() and path.stat().st_size == size and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        if not download:
            raise RuntimeError("缺少已校验模型，请运行 python -m harness.embeddings")
        with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
            content = response.read(size + 1)
        if len(content) != size or sha256(content).hexdigest() != digest:
            raise ValueError(f"{name} 内容校验未通过")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


class BGE:
    calibrated = True

    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ensure_files()
        self.encoder = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
        self.encoder.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(FOLDER / "onnx/model_quantized.onnx"),
                                            options, providers=["CPUExecutionProvider"])

    @lru_cache(maxsize=256)
    def __call__(self, text):
        import numpy as np
        v = self.encoder.encode(text)
        arrays = {"input_ids": v.ids, "attention_mask": v.attention_mask, "token_type_ids": v.type_ids}
        inputs = {i.name: np.array([arrays[i.name]], dtype=np.int64) for i in self.session.get_inputs()}
        vector = self.session.run(None, inputs)[0][0, 0]
        return tuple((vector / max(float(np.linalg.norm(vector)), 1e-9)).tolist())


if __name__ == "__main__":
    ensure_files(download=True)
    print("BGE 模型和分词器已校验")

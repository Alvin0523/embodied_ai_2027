"""CPU-only processor fixture test, independent of a trained mixed model or model output."""
import json
import os
from pathlib import Path
import tempfile

from g1_open_dev import MIX, G1, TAG, selftest, load_data, verify_mixed, read
from g1d6_modality import galbot_config
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor


def main():
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    os.chdir(G1/"cwd-test")
    processor=Gr00tN1d7Processor.from_pretrained(
        G1/"clean-d6",modality_configs={TAG:galbot_config},model_name="nvidia/Cosmos-Reason2-2B",
        strict_action_padding_mask=True,local_files_only=True)
    processor.set_statistics({TAG:read(MIX/"mix-stats.json")},override=True)
    with tempfile.TemporaryDirectory(dir=MIX) as td:
        root=Path(td)
        processor.save_pretrained(root)
        assert verify_mixed(root)==24
        data,task,ids=load_data(False)
        assert len(ids)==3519
        selftest(dict(step="CPU mixed processor only",codec="D6",width=24,processor=str(root)),data,task,ids)
        stats=read(root/"statistics.json")
        stats[TAG]["action"]["control"]["q01"][0]+=.001
        (root/"statistics.json").write_text(json.dumps(stats))
        try:
            verify_mixed(root)
        except AssertionError as e:
            assert e.args[0]==("action","q01")
            print("Incorrect mixed normalization rejected")
        else:
            raise RuntimeError("Bad sample normalization accepted")
    print("PASS. No model or policy actions were run.")


if __name__=="__main__":
    main()

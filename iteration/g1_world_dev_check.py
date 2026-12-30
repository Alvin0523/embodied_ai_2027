"""CPU-only verification with a real NVIDIA saved processor and no model."""
import json
import os
from pathlib import Path
import tempfile

from g1_world_dev import TRAIN, ROOT, G1, TAG, selftest, load_data, verify_stats, read
from g1_world_modality import galbot_config
from gr00t.data.dataset.fast_sharded_dataset import FastShardedMixtureDataset, FastShardedSingleStepDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor


def main():
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    os.chdir(G1/"cwd-test")
    processor=Gr00tN1d7Processor.from_pretrained(
        G1/"clean-d6",modality_configs={TAG:galbot_config},model_name="nvidia/Cosmos-Reason2-2B",
        strict_action_padding_mask=True,local_files_only=True)
    ds=FastShardedSingleStepDataset(dataset_path=TRAIN,embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        modality_configs=galbot_config,seed=42,episode_sampling_rate=0.02,shard_size=1024)
    mix=FastShardedMixtureDataset([ds],[1.],processor,seed=42,override_pretraining_statistics=True)
    assert len(mix.shard_sampling_schedule)>0
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        root=Path(td)
        processor.save_pretrained(root)
        assert verify_stats(root)==24
        data,task,ids=load_data(False)
        assert len(ids)==3519
        selftest(dict(step="CPU world processor only",codec="G4-WORLD-D6",width=24,processor=str(root)),data,task,ids)
        stats=read(root/"statistics.json")
        stats[TAG]["state"]["joint_pos"]["min"][77]+=.001
        (root/"statistics.json").write_text(json.dumps(stats))
        try:
            verify_stats(root)
        except AssertionError as e:
            assert e.args[0]==("state","min")
            print("Incorrect world-state normalization rejected")
        else:
            raise RuntimeError("Bad sample normalization accepted")
    print("PASS. No model or policy actions were run.")


if __name__=="__main__":
    main()

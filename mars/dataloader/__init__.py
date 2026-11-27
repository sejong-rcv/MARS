"""mars.dataloader — dataset classes and DataLoader factory for the four retrieval benchmarks."""

import json
import os
import torch
from util import misc
from .base_dataset import SlotDataset, data_dir


class DiDeMo(SlotDataset):
    def __init__(self, args=None, tokenizer=None, image_processor=None,
                 split="train"):
        super().__init__(args, tokenizer=tokenizer,
                         image_processor=image_processor, split=split)
        annotations = json.load(
            open(os.path.join(data_dir(args), f"didemo_ret_{split}.json"))
        )
        self.data = []
        for i, anno in enumerate(annotations):
            vid = anno["video"].split(".")[0]
            if split == "test" or vid in self.feature_set:
                self.data.append({
                    "vid": vid,
                    "text": (" ".join(anno["caption"])).strip(),
                    "q_id": i,
                })
        print(f"[DiDeMo] {split}: "
              f"{len(self.data)}/{len(annotations)}  "
              f"M={self.M}")


class MSRVTT(SlotDataset):
    def __init__(self, args=None, tokenizer=None, image_processor=None,
                 split="train"):
        super().__init__(args, tokenizer=tokenizer,
                         image_processor=image_processor, split=split)
        annotations = json.load(
            open(os.path.join(data_dir(args), f"msrvtt_ret_{split}.json"))
        )
        self.data = []
        for i, anno in enumerate(annotations):
            vid = anno["video"].split(".")[0]
            if split == "test" or vid in self.feature_set:
                self.data.append({
                    "vid": vid,
                    "text": anno["caption"].strip(),
                    "q_id": i,
                })
        print(f"[MSRVTT] {split}: "
              f"{len(self.data)}/{len(annotations)}  "
              f"M={self.M}")


class ActivityNet(SlotDataset):
    def __init__(self, args=None, tokenizer=None, image_processor=None,
                 split="train"):
        super().__init__(args, tokenizer=tokenizer,
                         image_processor=image_processor, split=split)
        ann_file = ("anet_ret_train.json" if split == "train"
                    else "anet_ret_val_1.json")
        annotations = json.load(open(os.path.join(data_dir(args), ann_file)))
        self.data = []
        for i, anno in enumerate(annotations):
            vid = anno["video"].split(".")[0]
            if split == "test" or vid in self.feature_set:
                self.data.append({
                    "vid": vid,
                    "text": ("".join(anno["caption"])).strip(),
                    "q_id": i,
                })
        print(f"[ActivityNet] {split}: "
              f"{len(self.data)}/{len(annotations)}  "
              f"M={self.M}")


class LSMDC(SlotDataset):
    def __init__(self, args=None, tokenizer=None, image_processor=None,
                 split="train"):
        super().__init__(args, tokenizer=tokenizer,
                         image_processor=image_processor, split=split)
        ann_file = ("lsmdc_ret_train.json" if split == "train"
                    else "lsmdc_ret_test_1000.json")
        annotations = json.load(open(os.path.join(data_dir(args), ann_file)))
        self.data = []
        for i, anno in enumerate(annotations):
            vid = anno["video"][:-4].split("/")[1]
            if split == "test" or vid in self.feature_set:
                self.data.append({
                    "vid": vid,
                    "text": anno["caption"].strip(),
                    "q_id": i,
                })
        print(f"[LSMDC] {split}: "
              f"{len(self.data)}/{len(annotations)}  "
              f"M={self.M}")


_DATASET_MAP = {
    "DiDeMo": DiDeMo,
    "MSRVTT": MSRVTT,
    "ActivityNet": ActivityNet,
    "LSMDC": LSMDC,
}


def load_data_slots(args, tokenizer=None, image_processor=None, split="train"):
    cls = _DATASET_MAP[args.dataset]
    dataset = cls(args=args, tokenizer=tokenizer,
                  image_processor=image_processor, split=split)

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()
    sampler = torch.utils.data.DistributedSampler(
        dataset, num_replicas=num_tasks, rank=global_rank,
        shuffle=(split == "train"),
    )
    batch_size = args.batch_size if split == "train" else args.batch_size_eval
    return torch.utils.data.DataLoader(
        dataset, sampler=sampler, batch_size=batch_size,
        num_workers=args.num_workers, collate_fn=dataset.collate_fn,
        pin_memory=args.pin_mem, drop_last=False,
    )

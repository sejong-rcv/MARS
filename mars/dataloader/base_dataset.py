"""mars.dataloader.base_dataset — dataset base class and collator.

Prompts (Qwen2 chat template):

    video: "<image>\\nRepresent this video in detail."
    text:  "{text}\\nRepresent this text in detail."

The assistant turn is only the M retrieval slot tokens:

    "<slot_1> <slot_2> ... <slot_M>"
"""

import glob
import os

import torch
from torch.utils.data import Dataset

from videochat_flash.conversation import (
    conv_templates,
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def data_dir(args) -> str:
    """Resolve <data_root>/<dataset>. Defaults to the legacy "./data"."""
    return os.path.join(getattr(args, "data_root", "./data"), args.dataset)


class SlotDataset(Dataset):
    def __init__(self, args, tokenizer=None, image_processor=None, split=None):
        self.args = args
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.split = split

        feat_glob = os.path.join(data_dir(args), "features", "*.pth")
        self.features = glob.glob(feat_glob)
        if not self.features:
            raise FileNotFoundError(
                f"No .pth video features matched {feat_glob!r}. Point "
                f"--data_root at the right directory, or extract features "
                f"first (see scripts/extract.sh). Continuing would silently "
                f"feed all-zero video features to every sample."
            )
        self.feature_set = {
            os.path.splitext(os.path.basename(p))[0] for p in self.features
        }

        self.M: int = int(getattr(args, "M", 4))
        assert self.M >= 1, f"args.M must be >= 1 (got {self.M})"

    def load_video_feature(self, vid):
        vid = str(vid)
        path = os.path.join(data_dir(self.args), "features", f"{vid}.pth")
        if vid not in self.feature_set:
            return torch.zeros(4, 64, 1024)
        return torch.load(path, weights_only=True)

    def tokenizer_image_token(self, prompt, tokenizer,
                              image_token_index=IMAGE_TOKEN_INDEX):
        prompt_chunks = [tokenizer(chunk).input_ids
                         for chunk in prompt.split("<image>")]

        def insert_separator(X, sep):
            return [ele for sub in zip(X, [sep] * len(X))
                    for ele in sub][:-1]

        input_ids = []
        offset = 0
        if (prompt_chunks and prompt_chunks[0]
                and prompt_chunks[0][0] == tokenizer.bos_token_id):
            offset = 1
            input_ids.append(prompt_chunks[0][0])
        for x in insert_separator(prompt_chunks,
                                   [image_token_index] * (offset + 1)):
            input_ids.extend(x[offset:])
        return torch.tensor(input_ids, dtype=torch.long)

    def _assistant_str(self) -> str:
        return " ".join(f"<slot_{m+1}>" for m in range(self.M))

    def _build_prompt(self, head: str):
        conv = conv_templates["qwen_2"].copy()
        conv.append_message(conv.roles[0], head)
        conv.append_message(conv.roles[1], self._assistant_str())
        ids = self.tokenizer_image_token(
            conv.get_prompt(), self.tokenizer, IMAGE_TOKEN_INDEX
        )
        mask = ids.ne(self.tokenizer.pad_token_id).long()
        return ids, mask

    def get_video_prompt(self):
        if getattr(self.args, "use_summarize_prompt", False):
            head = f"{DEFAULT_IMAGE_TOKEN}\nSummarize above video in one word: "
        else:
            head = f"{DEFAULT_IMAGE_TOKEN}\nRepresent this video in detail."
        return self._build_prompt(head)

    def get_text_prompt(self, text: str):
        if getattr(self.args, "use_summarize_prompt", False):
            head = f"{text}\nSummarize above sentence in one word: "
        else:
            head = f"{text}\nRepresent this text in detail."
        return self._build_prompt(head)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        vid = str(item["vid"])
        q_id = int(item["q_id"]) if "q_id" in item else idx

        video = self.load_video_feature(vid)
        v_ids, v_mask = self.get_video_prompt()
        t_ids, t_mask = self.get_text_prompt(item["text"])

        return {
            "vid": vid,
            "q_id": q_id,
            "data_idx": idx,
            "video": video,
            "text": item["text"],
            "video_prompt_ids": v_ids,
            "video_prompt_masks": v_mask,
            "text_prompt_ids": t_ids,
            "text_prompt_masks": t_mask,
        }

    def collate_fn(self, batch):
        bs = len(batch)
        pad_id = self.tokenizer.pad_token_id

        def left_pad(name, pad_value, dtype=None):
            tensors = [b[name] for b in batch]
            max_len = max(int(t.numel()) for t in tensors)
            if dtype is None:
                dtype = tensors[0].dtype
            out = torch.full((bs, max_len), pad_value, dtype=dtype)
            for i, t in enumerate(tensors):
                cur = int(t.numel())
                out[i, -cur:] = t
            return out

        return {
            "vid": [b["vid"] for b in batch],
            "q_id": torch.tensor(
                [b["q_id"] for b in batch], dtype=torch.long
            ),
            "data_idx": torch.tensor(
                [b["data_idx"] for b in batch], dtype=torch.long
            ),
            "video": [b["video"] for b in batch],
            "text": [b["text"] for b in batch],
            "video_prompt_ids": left_pad("video_prompt_ids", pad_id),
            "video_prompt_masks": left_pad("video_prompt_masks", 0),
            "text_prompt_ids": left_pad("text_prompt_ids", pad_id),
            "text_prompt_masks": left_pad("text_prompt_masks", 0),
        }

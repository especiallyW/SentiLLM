import torch
from .utils import load_pickle


class MOSIDataset:
    def __init__(self, config, split, tokenizer):
        self.config = config
        self.split = split
        self.tokenizer = tokenizer
        self._init_data()

    def _init_data(self):
        DATA_PATH = str(self.config.root_path)
        CACHE_PATH = f"{DATA_PATH}/aligned_50.pkl"
        data_list = load_pickle(CACHE_PATH)[self.split]

        self.ids = data_list['id']
        self.audios = data_list['audio']
        self.visions = data_list['vision']
        self.texts = data_list['text']
        self.raw_text = data_list['raw_text']
        self.labels = data_list['regression_labels']
        self.annotations = data_list['annotations']

    def __len__(self):
        return len(self.labels)

    def get_feature_dim(self):
        return self.texts.shape[2], self.audios.shape[2], self.visions.shape[2]

    def __getitem__(self, idx):
        text_token = self.tokenizer(
            self.raw_text[idx],
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )

        data = {
            'id': self.ids[idx],
            'name': 'mosi',
            'audio': torch.Tensor(self.audios[idx]),
            'vision': torch.Tensor(self.visions[idx]),
            'input_ids': text_token['input_ids'],
            'attention_mask': text_token['attention_mask'],
            'raw_text': self.raw_text[idx],
            'labels': torch.Tensor(self.labels[idx].reshape(-1)),
            'annotations': self.annotations[idx],
        }
        return data


class MOSEIDataset:
    def __init__(self, config, split, tokenizer):
        self.config = config
        self.split = split
        self.tokenizer = tokenizer
        self._init_data()

    def _init_data(self):
        DATA_PATH = str(self.config.root_path)
        CACHE_PATH = f"{DATA_PATH}/aligned_50.pkl"
        data_list = load_pickle(CACHE_PATH)[self.split]

        self.ids = data_list['id']
        self.audios = data_list['audio']
        self.visions = data_list['vision']
        self.texts = data_list['text']
        self.raw_text = data_list['raw_text']
        self.labels = data_list['regression_labels']
        self.annotations = data_list['annotations']

    def __len__(self):
        return len(self.labels)

    def get_feature_dim(self):
        return self.texts.shape[2], self.audios.shape[2], self.visions.shape[2]

    def __getitem__(self, idx):
        text_token = self.tokenizer(
            self.raw_text[idx],
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )

        data = {
            'id': self.ids[idx],
            'name': 'mosei',
            'audio': torch.Tensor(self.audios[idx]),
            'vision': torch.Tensor(self.visions[idx]),
            'input_ids': text_token['input_ids'],
            'attention_mask': text_token['attention_mask'],
            'raw_text': self.raw_text[idx],
            'labels': torch.Tensor(self.labels[idx].reshape(-1)),
            'annotations': self.annotations[idx],
        }
        return data


class UR_FUNNY:
    def __init__(self, config):

        DATA_PATH = str(config.dataset_dir)
        CACHE_PATH = DATA_PATH + '/embedding_and_mapping.pt'

        # If cached data if already exists
        self.train = load_pickle(DATA_PATH + '/train.pkl')
        self.dev = load_pickle(DATA_PATH + '/dev.pkl')
        self.test = load_pickle(DATA_PATH + '/test.pkl')
        self.pretrained_emb, self.word2id = torch.load(CACHE_PATH)

    def get_data(self, mode):

        if mode == "train":
            return self.train  # , self.word2id, self.pretrained_emb
        elif mode == "valid":
            return self.dev  # , self.word2id, self.pretrained_emb
        elif mode == "test":
            return self.test  # , self.word2id, self.pretrained_emb
        else:
            print("Mode is not set properly (train/dev/test)")
            exit()


class CHSIMSData:
    def __init__(self, config, split, tokenizer):
        self.config = config
        self.split = split
        self.tokenizer = tokenizer
        self._init_data()

    def _init_data(self):
        DATA_PATH = str(self.config.root_path)
        CACHE_PATH = f"{DATA_PATH}/unaligned_39.pkl"

        self.data = load_pickle(CACHE_PATH)[self.split]

        self.ids = self.data['id']
        self.audios = self.data['audio']
        self.visions = self.data['vision']
        self.texts = self.data['text']
        self.audio_lengths = self.data['audio_lengths']
        self.vision_lengths = self.data['vision_lengths']
        self.raw_text = self.data['raw_text']
        self.labels = self.data['regression_labels']
        self.classification_labels = self.data['classification_labels']

    def get_feature_dim(self):
        return self.texts.shape[2], self.audios.shape[2], self.visions.shape[2]

    def get_seq_len(self):
        return self.texts.shape[1], self.audios.shape[1], self.visions.shape[1]

    def __len__(self):
        return self.data['audio'].shape[0]

    def __getitem__(self, idx):
        text_token = self.tokenizer(
            self.raw_text[idx],
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )

        return {
            'id': self.ids[idx],
            'name': 'sims',
            'audio': torch.Tensor(self.audios[idx]),
            'vision': torch.Tensor(self.visions[idx]),
            'input_ids': text_token['input_ids'],
            'audio_lengths': self.audio_lengths[idx],
            'vision_lengths': self.vision_lengths[idx],
            'attention_mask': text_token['attention_mask'],
            'labels': torch.Tensor(self.labels[idx].reshape(-1)),
        }


class CHSIMSV2Data:
    def __init__(self, config, split, tokenizer):
        self.config = config
        self.split = split
        self.tokenizer = tokenizer
        self._init_data()

    def _init_data(self):
        DATA_PATH = str(self.config.root_path)
        CACHE_PATH = f"{DATA_PATH}/unaligned.pkl"

        self.data = load_pickle(CACHE_PATH)[self.split]

        self.ids = self.data['id']
        self.audios = self.data['audio']
        self.visions = self.data['vision']
        self.texts = self.data['text']
        self.audio_lengths = self.data['audio_lengths']
        self.vision_lengths = self.data['vision_lengths']
        self.raw_text = self.data['raw_text']
        self.labels = self.data['regression_labels']
        self.annotations = self.data['annotations']

    def get_feature_dim(self):
        return self.texts.shape[2], self.audios.shape[2], self.visions.shape[2]

    def get_seq_len(self):
        return self.texts.shape[1], self.audios.shape[1], self.visions.shape[1]

    def __len__(self):
        return self.data['audio'].shape[0]

    def __getitem__(self, idx):
        text_token = self.tokenizer(
            self.raw_text[idx],
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )

        return {
            'id': self.ids[idx],
            'name': 'simsv2',
            'audio': torch.Tensor(self.audios[idx]),
            'vision': torch.Tensor(self.visions[idx]),
            'input_ids': text_token['input_ids'],
            'audio_lengths': self.audio_lengths[idx],
            'vision_lengths': self.vision_lengths[idx],
            'attention_mask': text_token['attention_mask'],
            'labels': torch.Tensor(self.labels[idx].reshape(-1)),
        }

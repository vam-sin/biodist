from typing import Union

class NucleotideTokenizer:
    def __init__(self, tokens: list[str] = ["A", "T", "G", "C"], pad_token="[PAD]", unk_token="[UNK]"):
        self.tokens = [pad_token, unk_token] + tokens

        self.pad_token = pad_token
        self.unk_token = unk_token

        self.vocab = {t: i for i, t in enumerate(self.tokens)}

    def _tokenize(self, text: str) -> list[str]:
        return list(text)

    def _convert_token_to_id(self, token: str) -> int:
        return self.vocab.get(token, self.vocab[self.unk_token])
    
    def convert_tokens_to_ids(self, tokens: Union[str, list[str]]) -> Union[int, list[int]]:
        if tokens is None:
            return None

        if isinstance(tokens, str):
            return self._convert_token_to_id(tokens)

        ids = []
        for token in tokens:
            ids.append(self._convert_token_to_id(token))
        return ids

    def get_vocab(self):
        return self.vocab

    def __len__(self):
        return len(self.vocab)
    
    def __call__(self, text: str) -> Union[int, list[int]]:
        tokenized_text = self._tokenize(text)
        return self.convert_tokens_to_ids(tokenized_text)

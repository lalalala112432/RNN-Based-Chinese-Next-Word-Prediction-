# This class manages the vocabulary, tokenization and word representation in one place
import jieba
from tqdm import tqdm

class JiebaTokenizer:
    # Manage special tokens in one place
    unk_token = '<unk>'

    def __init__(self, vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)
        self.word2index = {word: index for index, word in enumerate(vocab_list)}
        self.index2word = {index: word for index, word in enumerate(vocab_list)}
        # Manage special tokens in one place
        self.unk_token_index = self.word2index[self.unk_token]


    # Static method: a method that can be implemented without using an instance or class attributes
    @staticmethod
    def tokenize(text):
        # This function tokenizes a piece of text
        return jieba.lcut(text)

    def encode(self, text):
        # This function tokenizes the text and converts it into token ids
        tokens = self.tokenize(text)
        return [self.word2index.get(token, self.unk_token_index) for token in tokens]   # If the token is not in the vocabulary, return the index of the unknown token

    @classmethod
    def build_vocab(cls, sentences, vocab_path):
        """
        Build & save the vocabulary through a class method, making it easy to create JiebaTokenizer instances later
        :param sentences: list[str], list of all sentences
        :param vocab_path: save path of the vocabulary
        """
        # 1. Build the vocabulary
        # The properties of a set fit a vocabulary better: no duplicates, elements are hashable (e.g. numbers, strings)
        vocab_set = set()
        # Use jieba to split each sentence into tokens and put them into the vocabulary (duplicates are removed automatically thanks to the set)
        # tqdm is only used to display tokenization progress
        for sentence in tqdm(sentences, desc = 'Building vocab'):
            vocab_set.update(cls.tokenize(sentence))
        # Since the mapping needs an order, convert back to a list, and add the [<unk>] token as a fallback for unknown tokens
        vocab_list = [cls.unk_token] + list(vocab_set)
        print('Vocab size:', len(vocab_list))

        # 2. Save the vocabulary
        # Format: one token per line (the line number can serve as the token's index)
        with open(vocab_path, 'w', encoding = 'utf-8') as f:
            # Use the newline character as the separator to join all list elements, then write to vocab.txt --> one token per line
            f.write('\n'.join(vocab_list))

    @classmethod
    def from_vocab(cls, vocab_path):
        """
        Factory method: read the vocabulary at a given path to get vocab_list, and build a JiebaTokenizer instance from it
        :param vocab_path: vocabulary path
        :return: vocabulary (list[str])
        """
        with open(vocab_path, 'r', encoding = 'utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]  # f.readlines() keeps the trailing \n on each line, so the extra whitespace must be stripped

        return cls(vocab_list)


if __name__ == '__main__':
    import config
    # The vocabulary has already been built, so skip the build_vocab() step
    # JiebaTokenizer.build_vocab()

    # Create an instance using the factory method
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR / 'vocab.txt')
    print(f'Vocab size: {tokenizer.vocab_size}')
    print(f'Special token: {tokenizer.unk_token}')
    print(tokenizer.encode('今天天气不错哦'))

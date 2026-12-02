# This file preprocesses the data (jsonl format) --> results: a vocab.txt vocabulary; a train.jsonl training set; a test.jsonl test set
# Data source: https://huggingface.co/datasets/Jax-dan/HundredCV-Chat
import pandas as pd
import config
from sklearn.model_selection import train_test_split
import jieba    # Tokenizer tool
from tqdm import tqdm    # tqdm is a third-party Python library used to add progress bars to loops and iterations
from tokenizer import JiebaTokenizer

def build_dataset(sentences, tokenizer: JiebaTokenizer):
    # This function builds the training and test sets
    # Idea: (tokenize each sentence into tokens, map the tokens into a language the computer understands (IDs), give each x a fixed token length (sliding window), and add the label y)

    # Split each sentence in sentences into a tokens list, and convert each token into an id
    indexed_sentences = [tokenizer.encode(sentence) for sentence in sentences]

    # Build x and y
    # Structure: [{'input': [1, 2, 3, 4, 5], 'target': 6}, {'input': [2, 3, 4, 5, 6], 'target': 7}....]
    dataset = []
    for sentence in tqdm(indexed_sentences, desc = 'Building dataset'):
        for i in range(len(sentence) - config.SEQ_LEN):
            input = sentence[i:i+config.SEQ_LEN]
            target = sentence[i+config.SEQ_LEN]
            dataset.append({'input': input, 'target': target})

    return dataset


def process():
    print('Start processing data')

    # 1. Read the jsonl file
    # Note: the structure of json files is flexible (the whole file may be one json, or there may be multiple jsons), so you must tell pandas the structure of the json file for the read to succeed
    # For details on reading json files with pandas, see: https://pandas.pydata.org/docs/user_guide/io.html
    df = pd.read_json(path_or_buf = config.RAW_DATA_DIR / 'synthesized_.jsonl', orient = 'records', lines = True)
    # Looking at the jsonl data file, its format matches orient = 'records', lines = True (for details see the description of write json formats in test/test_json.py)
    # Input types of path_or_buf:
        # Local file path -> e.g. 'df.json', the most common usage
        # URL -> e.g. 'https://.../data.json', read directly from the network
        # File object -> e.g. open('df.json'), you must open/close the file yourself
        # JSON string -> e.g. '{"A":1}', the content itself is JSON text
        # In-memory buffer -> e.g. StringIO(...), commonly used for testing or stream processing, no need to write to disk
        # Compressed file -> e.g. 'df.json.gz', pandas decompresses it automatically
    # Note: about paths: if you run from a terminal in another environment (e.g. a cloud service), a relative path passed to path_or_buf is relative not to this file, but to the current working directory
    # Therefore, to adapt to different working directories in different runtime environments, use Path objects to handle paths dynamically
    # Note: when testing your own code, you can't test on all the data every time; use .sample(frac=0.1) to take 10% of the data for testing the code

    # 2. Extract all dialog sentences
    sentences = []
    # Note: in the raw dialog data, each row of df['dialog'] is a list with multiple elements (representing many dialog sentences); each one must be added to the sentences list as a separate element
    for dialog in df['dialog']:
        for sentence in dialog:
            # For each sentence, keep only the dialog content; user1：, user2： are not needed
            sentences.append(sentence.split('：')[1])
    print('Total number of sentences:', len(sentences))

    # 3. Split the dataset
    # Split before tokenization and word representation, because the vocabulary and mapping must only come from the training set; using the training and test sets together would cause data leakage
    train_sentences, test_sentences = train_test_split(sentences, test_size = 0.2)

    # 4. Build the vocabulary (based on the training set)
    JiebaTokenizer.build_vocab(train_sentences, config.MODELS_DIR/'vocab.txt')

    # 6. Build the training set
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR/'vocab.txt')
    train_dataset = build_dataset(train_sentences, tokenizer)


    # 7. Save the training set
    # Convert the train_dataset list into a DataFrame before it can be written in jsonl format (one line per record)
    # Storage format requirement: orient='records', lines=True
    pd.DataFrame(train_dataset).to_json(config.PROCESSED_DATA_DIR/'train.jsonl', orient='records', lines=True)

    # 8. Build the test set (same idea as building the training set)
    test_dataset = build_dataset(test_sentences, tokenizer)

    # 9. Save the test set (same idea as saving the training set)
    pd.DataFrame(test_dataset).to_json(config.PROCESSED_DATA_DIR / 'test.jsonl',
                                        orient = 'records', lines = True)

    print('Data processing finished')


if __name__ == '__main__':
    process()

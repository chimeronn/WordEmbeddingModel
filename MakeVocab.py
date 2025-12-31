from datasets import load_dataset
import pandas as pd
import json

train = load_dataset('dair-ai/emotion', split = 'train')
validation = load_dataset('dair-ai/emotion', split = 'validation')
test = load_dataset('dair-ai/emotion', split = 'test')

train_df = train.to_pandas()
validation_df = validation.to_pandas()
test_df = test.to_pandas()

# Labeling for sentiment analysis, work on later

# for index, row in train_df.iterrows():
#     currLabel = row['label']
#     if currLabel != 0:
#         row['label'] = 1

# for index, row in validation_df.iterrows():
#     currLabel = row['label']
#     if currLabel != 0:
#         row['label'] = 1

# for index, row in test_df.iterrows():
#     currLabel = row['label']
#     if currLabel != 0:
#         row['label'] = 1

def get_vocab(data):
    index = 0
    wordToIndex = dict()
    indexToWord = dict()
    currWords = set()

    for idx, row in train_df.iterrows():
        currSentence = row['text']
        for word in currSentence.split():
            if word not in currWords:
                currWords.add(word)
                wordToIndex[word] = index
                indexToWord[index] = word
                index += 1
    return index, wordToIndex, indexToWord

vocab_size, wordToIndex, indexToWord = get_vocab(train_df)

data = {
    'wordToIndex': wordToIndex,
    'indexToWord': indexToWord,
    'vocab_size': vocab_size
}

with open('vocab.json', 'w') as f:
    json.dump(data, f)

train_df.to_csv('training.csv')
validation_df.to_csv('validation.csv')
test_df.to_csv('test.csv')
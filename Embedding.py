import numpy as np
import json
import pandas as pd

class EmbeddingModel:
    # Constructor to initialize the EmbeddingModel class
    # Parameters:
    # dim: Dimension of the embedding vectors (default is 128)
    def __init__(self, dim = 128):
        with open('vocab.json', 'r') as f:
            vocab_data = json.load(f)
        
        self.wordToIndex = {k: int(v) for k, v in vocab_data['wordToIndex'].items()}
        self.indexToWord = {int(k): v for k, v in vocab_data['indexToWord'].items()}
        self.vocab_size = vocab_data['vocab_size']
        self.dim = dim

        self.embedding_matrix = np.random.uniform(-0.01, 0.01, (self.vocab_size, dim))
        self.deembedding_matrix = np.random.uniform(-0.01, 0.01, (dim, self.vocab_size))
        self.train_df = pd.read_csv("training.csv", index_col=0)
        self.validation_df = pd.read_csv("validation.csv", index_col=0)
        self.test_df = pd.read_csv("test.csv", index_col=0)
    
    # Method to load pre-trained embedding and de-embedding matrices from .npy files
    def load(self):
        self.embedding_matrix = np.load('embedding_matrix.npy')
        self.deembedding_matrix = np.load('deembedding_matrix.npy')
    
    # Method to compute the softmax of a vector
    def softmax(self, x):
        e_x = np.exp(x - np.max(x))
        return e_x / np.sum(e_x)

    # Method to compute the cross-entropy loss between predicted and actual indices
    def cross_entropy_loss(self, pred_vector, actual_index):
        return -np.log(pred_vector[actual_index] + 1e-9)
    
    # Method to train the embedding model using the CBOW approach
    def train(self, num_iter = 1000, learning_rate = 0.01):
        for iter in range(1, num_iter + 1):
            avg_loss = 0
            numLoops = 0
            for index, row in self.train_df.iterrows():
                sentence = row['text']
                sentence_split = sentence.split()

                for word_index in range(0, len(sentence_split)):
                    # Obtain a vector representation of the context words surrounding the target word
                    cbow_len, cbow_vector, context_indices = self.get_cbow_vector(sentence, word_index)

                    # Pass the context vector through the embedding matrix to get the embedding of the context
                    embedding_vector = (1 / cbow_len) * (cbow_vector @ self.embedding_matrix)

                    # Pass the embedding through the de-embedding matrix and softmax activation function to get scores for all words
                    deembedding_vector = embedding_vector @ self.deembedding_matrix
                    prob_vector = self.softmax(deembedding_vector)

                    # Softmax backpropagation fpr the de-embedding matrix
                    e = prob_vector.copy()
                    e[self.wordToIndex[sentence_split[word_index]]] -= 1

                    grad_deem = np.outer(embedding_vector, e)

                    # Gradient for the embedding matrix using chain rule
                    grad_em = (1 / cbow_len) * np.dot(self.deembedding_matrix, e)

                    self.deembedding_matrix -= learning_rate * grad_deem
                    for idx in context_indices:
                        self.embedding_matrix[idx] -= learning_rate * grad_em

                    # Keep track of loss for debugging and monitoring training progress
                    loss = self.cross_entropy_loss(prob_vector, self.wordToIndex[sentence_split[word_index]])
                    avg_loss += loss
                    numLoops += 1
            print(f"iter done, loss {loss}")
            avg_loss /= numLoops
            if iter % 10 == 0:
                # Save the embedding and de-embedding matrices every 10 iterations
                np.save("embedding_matrix_demo.npy", self.embedding_matrix)
                np.save("deembedding_matrix_demo.npy", self.deembedding_matrix)
                print(f"Iter {iter}, avg loss {avg_loss}")
                
        np.save("embedding_matrix_demo.npy", self.embedding_matrix)
        np.save("deembedding_matrix_demo.npy", self.deembedding_matrix)
    
    # Method to retrieve the embedding vector for a given word
    def getWordEmbedding(self, word):
        index = self.wordToIndex[word]
        word_vector = np.zeros(self.vocab_size)
        word_vector[index] = 1

        embedding_vector = word_vector @ self.embedding_matrix
        return embedding_vector
    
    # Method to compute the distance between two words in the embedding space
    def getDistance(self, word1, word2):
        return np.linalg.norm(word2 - word1)
    
    # Method to compute the projection of one word vector onto another (similarity)
    def getProjection(self, word1, word2):
        return (np.dot(word1, word2) / np.dot(word2, word2))

    # Helper method to get the CBOW vector and context indices for a given word in a sentence
    def get_cbow_vector(self, sentence, index, window_len=7):
        sentence_split = sentence.split()
        cbow_vector = np.zeros(self.vocab_size)

        half_window = window_len // 2
        left_index = max(0, index - half_window)
        right_index = min(len(sentence_split), index + half_window + 1)

        cbow_len = right_index - left_index + 1
        context_indices = []
        for i in range(left_index, right_index):
            if i == index:
                continue
            word = sentence_split[i]
            if word in self.wordToIndex:
                context_indices.append(self.wordToIndex[word])
                cbow_vector[self.wordToIndex[word]] = 1

        return cbow_len, cbow_vector, context_indices
from Embedding import EmbeddingModel

em = EmbeddingModel()
em.load()

embed1 = em.getWordEmbedding('sad')
embed2 = em.getWordEmbedding('unhappy')
print(em.getProjection(embed1, embed2))
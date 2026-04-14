import nltk
import numpy as np
from nltk.stem.porter import PorterStemmer

# Add both of these lines
nltk.download('punkt')
nltk.download('punkt_tab') 

stemmer = PorterStemmer()

def tokenize(sentence):
    """
    Split sentence into an array of words/tokens
    Example: "How are you?" -> ["How", "are", "you", "?"]
    """
    return nltk.word_tokenize(sentence)

def stem(word):
    """
    Find the root form of the word
    Example: ["exams", "examining", "examined"] -> "exam"
    """
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, all_words):
    """
    Return an array of 0s and 1s for the words present in the sentence
    Example:
    sentence = ["hello", "how", "are", "you"]
    words = ["hi", "hello", "I", "you", "bye", "thank", "cool"]
    bag   = [  0 ,    1 ,    0 ,   1 ,    0 ,    0 ,      0]
    """
    tokenized_sentence = [stem(w) for w in tokenized_sentence]
    bag = np.zeros(len(all_words), dtype=np.float32)
    for idx, w in enumerate(all_words):
        if w in tokenized_sentence:
            bag[idx] = 1.0
    return bag
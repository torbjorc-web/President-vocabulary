import os
import gensim
import spacy
from president_helper import read_file, process_speeches, merge_speeches, get_president_sentences, get_presidents_sentences, most_frequent_words


# =============================================================================
# TASK 1-2: Find all .txt speech files
# =============================================================================
files = sorted([file for file in os.listdir() if file[-4:] == '.txt'])
print(files)  # Task 2: View file names (comment out in production)


# =============================================================================
# TASK 3: Read each speech file into strings
# =============================================================================
speeches = [read_file(file) for file in files]


# =============================================================================
# TASK 4: Preprocess speeches into sentence-level word tokens
# =============================================================================
processed_speeches = process_speeches(speeches)


# =============================================================================
# TASK 5: Merge all speeches into single list of sentences
# =============================================================================
all_sentences = merge_speeches(processed_speeches)


# =============================================================================
# TASK 6: View most frequently used words across all speeches
# =============================================================================
most_freq_words = most_frequent_words(all_sentences)
print(most_freq_words)  # Task 6: View frequent words (comment out in production)


# =============================================================================
# TASK 7: Create Word2Vec model for all presidents' speeches
# =============================================================================
all_prez_embeddings = gensim.models.Word2Vec(
    all_sentences, 
    size=96, 
    window=5, 
    min_count=1, 
    workers=2, 
    sg=1
)


# =============================================================================
# TASK 8: Find words similar to "freedom" (all presidents)
# =============================================================================
similar_to_freedom = all_prez_embeddings.most_similar("freedom", topn=20)
print(similar_to_freedom)  # View results


# =============================================================================
# TASK 10: Get Franklin D. Roosevelt's sentences
# =============================================================================
roosevelt_sentences = get_president_sentences("franklin-d-roosevelt")


# =============================================================================
# TASK 11: View Roosevelt's most frequently used words
# =============================================================================
roosevelt_most_freq_words = most_frequent_words(roosevelt_sentences)
print(roosevelt_most_freq_words)  # Comment out in production


# =============================================================================
# TASK 12: Create Word2Vec model for Roosevelt only
# =============================================================================
roosevelt_embeddings = gensim.models.Word2Vec(
    roosevelt_sentences, 
    size=96, 
    window=5, 
    min_count=1, 
    workers=2, 
    sg=1
)


# =============================================================================
# TASK 13: Find words similar to "freedom" (Roosevelt only)
# =============================================================================
roosevelt_similar_to_freedom = roosevelt_embeddings.most_similar("freedom", topn=20)
print(roosevelt_similar_to_freedom)  # Compare with all_prez_embeddings


# =============================================================================
# TASK 14: Get sentences from Mount Rushmore presidents
# =============================================================================
rushmore_prez_sentences = get_presidents_sentences(
    ["washington", "jefferson", "lincoln", "theodore-roosevelt"]
)


# =============================================================================
# TASK 15: View Mount Rushmore presidents' most frequent words
# =============================================================================
rushmore_most_freq_words = most_frequent_words(rushmore_prez_sentences)
print(rushmore_most_freq_words)  # Comment out in production


# =============================================================================
# TASK 16: Create Word2Vec model for Mount Rushmore presidents
# =============================================================================
rushmore_embeddings = gensim.models.Word2Vec(
    rushmore_prez_sentences, 
    size=96, 
    window=5, 
    min_count=1, 
    workers=2, 
    sg=1
)


# =============================================================================
# TASK 17: Find words similar to "freedom" (Mount Rushmore presidents)
# =============================================================================
rushmore_similar_to_freedom = rushmore_embeddings.most_similar("freedom", topn=20)
print(rushmore_similar_to_freedom)  # Compare with both previous models


# =============================================================================
# TASK 19: Custom president selection (example: Democratic presidents)
# =============================================================================
# Replace with your own selection (e.g., by party, era, or preference)
my_presidents = ["jfk", "lbj", "nixon", "ford", "carter", "biden"]
my_sentences = get_presidents_sentences(my_presidents)

my_embeddings = gensim.models.Word2Vec(
    my_sentences, 
    size=96, 
    window=5, 
    min_count=1, 
    workers=2, 
    sg=1
)

my_similar_to_freedom = my_embeddings.most_similar("freedom", topn=20)
print(my_similar_to_freedom)  # Compare with other models

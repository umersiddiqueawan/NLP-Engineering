import re
import string
import numpy as np
import nltk


from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TweetTokenizer


def process_tweet(tweet):
    """Process tweet function.
    Input:
        tweet: a string containing a tweet
    Output:
        tweets_clean: a list of words containing the processed tweet

    """
    stemmer = PorterStemmer()
    stopwords_english = stopwords.words('english')
    # remove stock market tickers like $GE
    tweet = re.sub(r'\$\w*', '', tweet)
    # remove old style retweet text "RT"
    tweet = re.sub(r'^RT[\s]+', '', tweet)
    # remove hyperlinks
    tweet = re.sub(r'https?:\/\/.*[\r\n]*', '', tweet)
    # remove hashtags
    # only removing the hash # sign from the word
    tweet = re.sub(r'#', '', tweet)
    # tokenize tweets
    tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True,
                               reduce_len=True)
    tweet_tokens = tokenizer.tokenize(tweet)

    tweets_clean = []
    for word in tweet_tokens:
        if (word not in stopwords_english and  # remove stopwords
                word not in string.punctuation):  # remove punctuation
            # tweets_clean.append(word)
            stem_word = stemmer.stem(word)  # stemming word
            tweets_clean.append(stem_word)

    return tweets_clean


def build_freqs(tweets, ys):
    """Build frequencies.
    Input:
        tweets: a list of tweets
        ys: an m x 1 array with the sentiment label of each tweet
            (either 0 or 1)
    Output:
        freqs: a dictionary mapping each (word, sentiment) pair to its
        frequency
    """
    # Convert np array to list since zip needs an iterable.
    # The squeeze is necessary or the list ends up with one element.
    # Also note that this is just a NOP if ys is already a list.
    yslist = np.squeeze(ys).tolist()

    # Start with an empty dictionary and populate it by looping over all tweets
    # and over all processed words in each tweet.
    freqs = {}
    for y, tweet in zip(yslist, tweets):
        for word in process_tweet(tweet):
            pair = (word, y)
            if pair in freqs:
                freqs[pair] += 1
            else:
                freqs[pair] = 1

    return freqs

# NLTK requires you to download the stopwords list the first time you run it
nltk.download('stopwords')

# 1. Create some dummy tweets
dummy_tweets = [
    "I am so happy today! :-) #goodvibes https://example.com",     # Positive
    "RT @someone This is terrible, I hate the traffic. :(",        # Negative
    "I love learning NLP. It's so fun! $AAPL",                     # Positive
    "I am very sad and angry about the rain today."                # Negative
]

# 2. Create the corresponding labels (1 = positive, 0 = negative)
# We format it as a numpy array to match what your function expects
dummy_labels = np.array([1, 0, 1, 0])

# 3. Test the process_tweet function on the first tweet
print("--- Testing process_tweet ---")
print("Original:", dummy_tweets[0])
print("Processed:", process_tweet(dummy_tweets[0]))
print("\n")

# 4. Test the build_freqs function on the whole dummy dataset
print("--- Testing build_freqs ---")
frequencies = build_freqs(dummy_tweets, dummy_labels)

# Print the resulting dictionary
for pair, count in frequencies.items():
    print(f"{pair}: {count}")
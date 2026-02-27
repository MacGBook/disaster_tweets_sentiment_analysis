from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import csv

file_path = 'text.csv'

with open(file_path, newline='', encoding='utf-8') as csvfile:
    csv_reader = csv.reader(csvfile, delimiter=',')
    
    # Optional: Skip the header row if present
    # next(csv_reader, None)
    
    # Store all data in a list
    data = [row for row in csv_reader]
    
    string_list = []

    # Print the data
    for row in data:
        string_list.append(row[0])


for value in string_list:

    tweet = value

    # pre-process tweet and get rid of any @mention and url http
    tweet_words = []

    for word in tweet.split(' '):
        if word.startswith('@') and len(word) > 1:
            word = '@user'
    
        elif word.startswith('http'):
            word = "http"
        tweet_words.append(word)

    tweet_proc = " ".join(tweet_words)
    #print(tweet_proc)

    # load model and tokenizer
    roberta = "cardiffnlp/twitter-roberta-base-sentiment"

    model = AutoModelForSequenceClassification.from_pretrained(roberta)
    tokenizer = AutoTokenizer.from_pretrained(roberta)

    labels = ['Negative', 'Neutral', 'Positive']

    encoded_tweet = tokenizer(tweet_proc, return_tensors='pt')
    #print(encoded_tweet)

    # sentiment analysis
    # output = model(encoded_tweet['input_ids'], encoded_tweet['attention_mask'])
    output = model(**encoded_tweet)

    scores = output[0][0].detach().numpy()
    scores = softmax(scores)

    for i in range(len(scores)):
    
        l = labels[i]
        s = scores[i]
        print(l,s)


    row = []
    for label, score in zip(labels, scores):
        row.extend([label, float(score)])

    with open('test_results.csv', 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(row)
    

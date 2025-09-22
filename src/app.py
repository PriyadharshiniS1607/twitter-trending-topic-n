# src/app.py
import streamlit as st
import pandas as pd
import re
from bertopic import BERTopic
import plotly.express as px
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# -------------------------------
# Step 0: Session State Setup
# -------------------------------
if "refresh" not in st.session_state:
    st.session_state["refresh"] = 0

# -------------------------------
# Step 1: Load JSON Data
# -------------------------------
@st.cache_data
def load_data():
    data = pd.read_json("data/dataset_tweet-scraper_2024-03-04_15-52-13-507.json")
    return data

data = load_data()
st.title("Top 5 Trending Topics on Twitter")

# -------------------------------
# Step 2: Preprocess Tweets
# -------------------------------
CUSTOM_STOPWORDS = set([
    "amp", "its", "just", "thank", "thanks", "would", "could",
    "also", "like", "us", "im", "get", "one", "cop", "tweet",
    "news", "people", "says", "got", "today", "rt", "update"
])

def clean_text(text):
    text = re.sub(r"http\S+", "", text)       # Remove URLs
    text = re.sub(r"@\w+", "", text)          # Remove mentions
    text = re.sub(r"#\w+", "", text)          # Remove hashtags
    text = re.sub(r"\s+", " ", text)          # Remove extra spaces
    text = text.strip()
    
    words = text.split()
    words = [w for w in words if w.lower() not in ENGLISH_STOP_WORDS and w.lower() not in CUSTOM_STOPWORDS]
    return " ".join(words)

data['clean_text'] = data['text'].apply(clean_text)

# -------------------------------
# Step 3: Generate Topics
# -------------------------------
@st.cache_data
def get_topics(docs):
    topic_model = BERTopic(language="english", calculate_probabilities=True)
    topics, probs = topic_model.fit_transform(docs)
    
    # Reduce topics automatically
    topic_model.reduce_topics(docs=docs, nr_topics="auto")
    
    return topic_model, topics, probs

topic_model, topics, probs = get_topics(data['clean_text'])
data['topic'] = topics

# -------------------------------
# Step 4: Get Top 5 Human-Readable Topics
# -------------------------------
topic_info = topic_model.get_topic_info()
filtered_topics = topic_info[(topic_info['Topic'] != -1) & (topic_info['Count'] > 20)]
top_topics = filtered_topics.sort_values(by='Count', ascending=False).head(5)

human_readable_names = {}
st.subheader("Top 5 Trending Topics")
for topic in top_topics['Topic']:
    words = topic_model.get_topic(topic)
    readable_name = " ".join([w[0] for w in words[:3]]) if words else "No words"
    human_readable_names[topic] = readable_name
    st.markdown(f"*Topic {topic}: {readable_name}* - {len(data[data['topic']==topic])} tweets")

# -------------------------------
# Step 4.1: Download Sample Tweets for Top Topics
# -------------------------------
sample_tweets_list = []

for topic in top_topics['Topic']:
    sample_tweets = data[data['topic']==topic]['text'].sample(
        min(3, len(data[data['topic']==topic]))
    ).values
    for tweet in sample_tweets:
        sample_tweets_list.append({
            "Topic": human_readable_names[topic],
            "Tweet": tweet
        })

sample_tweets_df = pd.DataFrame(sample_tweets_list)
csv = sample_tweets_df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download Sample Tweets",
    data=csv,
    file_name='top5_sample_tweets.csv',
    mime='text/csv'
)

# -------------------------------
# Step 5: Track Topic Trends Over Time
# -------------------------------
data['created_at'] = pd.to_datetime(data['createdAt'])
trend = data.groupby([pd.Grouper(key='created_at', freq='W'), 'topic']).size().reset_index(name='count')
trend_top5 = trend[trend['topic'].isin(top_topics['Topic'])]

fig = px.line(trend_top5,
              x='created_at', y='count', color='topic',
              labels={'count':'Number of Tweets', 'created_at':'Week'},
              title='Trending Topics Over Time')
st.plotly_chart(fig)

# -------------------------------
# Step 6: Show Interactive Sample Tweets
# -------------------------------
st.subheader("Sample Tweets for Top Topics")
for topic in top_topics['Topic']:
    topic_name = human_readable_names[topic]
    with st.expander(f"Topic {topic}: {topic_name}"):
        sample_tweets = data[data['topic']==topic]['text'].sample(
            min(3, len(data[data['topic']==topic]))
        ).values
        for tweet in sample_tweets:
            # Highlight keywords
            highlighted_tweet = tweet
            for word in topic_name.split():
                highlighted_tweet = re.sub(f"(?i)\\b{word}\\b", f"**{word}**", highlighted_tweet)
            st.write("-", highlighted_tweet)

# -------------------------------
# Step 7: Refresh Button
# -------------------------------
if st.button("Refresh"):
    st.session_state["refresh"] += 1
    # Streamlit automatically reruns the script when session_state changes

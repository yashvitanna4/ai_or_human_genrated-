import streamlit as st
from transformers import GPT2Tokenizer, GPT2LMHeadModel
import torch
import nltk
from nltk.probability import FreqDist
import plotly.express as px
from collections import Counter
from nltk.corpus import stopwords
import string



try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")



st.set_page_config(
    page_title="GPT Text Analysis",
    layout="wide"
)


def calculate_perplexity(text):

    encodings = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    input_ids = encodings.input_ids

    with torch.no_grad():
        outputs = model(
            input_ids,
            labels=input_ids
        )

    loss = outputs.loss
    perplexity = torch.exp(loss)

    return perplexity.item()


def calculate_burstiness(text):

    # No punkt tokenizer needed
    tokens = text.lower().split()

    # Remove punctuation
    tokens = [
        word for word in tokens
        if word not in string.punctuation
    ]

    if len(tokens) == 0:
        return 0

    word_freq = FreqDist(tokens)

    repeated_count = sum(
        count > 1
        for count in word_freq.values()
    )

    burstiness_score = repeated_count / len(word_freq)

    return burstiness_score


def plot_top_repeated_words(text):

    tokens = text.lower().split()

    stop_words = set(stopwords.words('english'))

    tokens = [
        token for token in tokens
        if token not in stop_words
        and token not in string.punctuation
    ]

    if len(tokens) == 0:
        st.warning("No meaningful words found.")
        return

    word_counts = Counter(tokens)

    top_words = word_counts.most_common(10)

    words = [word for word, count in top_words]
    counts = [count for word, count in top_words]

    total_words = sum(counts)

    percentages = [
        (count / total_words) * 100
        for count in counts
    ]

    fig = px.bar(
        x=words,
        y=percentages,
        labels={
            'x': 'Words',
            'y': 'Percentage (%)'
        },
        title='Top 10 Most Repeated Words'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )



st.title("🤖 GPT Text Analysis")

text_area = st.text_area(
    "Enter your text here",
    height=250
)

if st.button("Analyze"):

    if text_area.strip() == "":
        st.warning("Please enter some text.")

    else:

        col1, col2, col3 = st.columns(3)



        with col1:
            st.subheader("📄 Input Text")
            st.write(text_area)

      

        with col2:

            st.subheader("📊 Analysis Results")

            try:

                perplexity = calculate_perplexity(text_area)

                burstiness_score = calculate_burstiness(
                    text_area
                )

                st.info(
                    f"Perplexity Score: {perplexity:.2f}"
                )

                st.info(
                    f"Burstiness Score: {burstiness_score:.2f}"
                )

                # Simple AI detection logic
                if perplexity < 50:
                    st.error(
                        "⚠️ Likely AI Generated Text"
                    )
                else:
                    st.success(
                        "✅ Likely Human Written Text"
                    )

            except Exception as e:

                st.error(f"Error: {e}")

    

        with col3:

            st.subheader("📈 Word Insights")

            plot_top_repeated_words(text_area)





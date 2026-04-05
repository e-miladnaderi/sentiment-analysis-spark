# Databricks notebook source
# DBTITLE 1,Install Python libraries
# MAGIC %pip install pyspark wordcloud matplotlib pandas scikit-learn nltk
# MAGIC %pip install --upgrade pip
# MAGIC %pip install --upgrade Pillow

# COMMAND ----------

# DBTITLE 1,Import required libraries
from pyspark.sql import SparkSession
from pyspark.sql import functions as func
from pyspark.sql.types import StringType
from pyspark.ml.feature import Tokenizer, CountVectorizer, IDF
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
nltk.download('stopwords')


# COMMAND ----------

# DBTITLE 1,Initialization
#Initialize Spark session
spark = SparkSession.builder.appName("Twitter Sentiment Analysis").getOrCreate()

#Load dataset
df = spark.read.csv("/FileStore/tables/training_1600000_processed_noemoticon.csv", inferSchema=True)

#Rename columns
df = df.withColumnRenamed('_c0', 'target').withColumnRenamed('_c5', 'text')
df.show()


# COMMAND ----------

# DBTITLE 1,text cleaning
#Change 4 to 1.0 and 0 to 0.0
df = df.withColumn("label", func.when(func.col("target") == 4, 1.0).otherwise(0.0)).drop("target")

stop_words = stopwords.words("english")
stop_words.extend(['amp', 'quot'])
stemmer = SnowballStemmer("english")
text_cleaner = "@\S+|https?:\S+|[^A-Za-z0-9]+"

#Define text cleaning function
def preprocess(text):
    #remove URL, usernames, and special characters and apply stemming
    text = re.sub(text_cleaner, ' ', str(text).lower()).strip()
    tokens = [stemmer.stem(token) for token in text.split() if token not in stop_words]
    return " ".join(tokens)

clean_text = func.udf(lambda x: preprocess(x), StringType())
df = df.withColumn("text_cleaned", clean_text(func.col("text"))).drop("text")
df.show()

# COMMAND ----------

# DBTITLE 1,Word cloud
#Convert Spark to Pandas
pandas_df = df.toPandas()

#Wordcloud for positive words
plt.figure(figsize=(20, 16))
positive_wc = WordCloud(max_words=2000, width=2000, height=1600).generate(
    " ".join(pandas_df[pandas_df["label"] == 1.0].text_cleaned)
)
plt.imshow(positive_wc, interpolation='bilinear')
plt.axis("off")
plt.title("Positive Words")
plt.show()

#Wordcloud for negative words
plt.figure(figsize=(20, 16))
negative_wc = WordCloud(max_words=2000, width=2000, height=1600).generate(
    " ".join(pandas_df[pandas_df["label"] == 0.0].text_cleaned)
)
plt.imshow(negative_wc, interpolation='bilinear')
plt.axis("off")
plt.title("Negetive words")
plt.show()


# COMMAND ----------

# DBTITLE 1,Tokenizer, Countvectorize, TF-IDF
#Tokenize
words_tokens = Tokenizer(inputCol="text_cleaned", outputCol="words_tokens").transform(df)

#CountVectorize
count_vectorizer = CountVectorizer(inputCol="words_tokens", outputCol="ocurrance")
cv_model = count_vectorizer.fit(words_tokens)
tf_data = cv_model.transform(words_tokens)

#Compute TF-IDF
idf = IDF(inputCol="ocurrance", outputCol="weight")
idf_model = idf.fit(tf_data)
df_final = idf_model.transform(tf_data).select("label", "weight")

words_tokens.show()
df.show()
tf_data.show()
df_final.show()

# COMMAND ----------

# DBTITLE 1,Split to train and test and make models
train, test = df_final.randomSplit([0.8, 0.2], seed=42)

#Train Logistic Regression
lr = LogisticRegression(labelCol="label", featuresCol="weight", maxIter=10)
lr_model = lr.fit(train)
lr_predictions = lr_model.transform(test)

#Train Naive Bayes
nb = NaiveBayes(labelCol="label", featuresCol="weight")
nb_model = nb.fit(train)
nb_predictions = nb_model.transform(test) 

# COMMAND ----------

# DBTITLE 1,Evaluate models
def evaluate_models(models_predictions):
    for model_name, predictions in models_predictions.items():
        preds = predictions.select("label", "prediction").toPandas()
        y_true, y_pred = preds["label"], preds["prediction"]

        #Calculation
        precision = classification_report(y_true, y_pred, output_dict=True)["1.0"]["precision"]
        recall = classification_report(y_true, y_pred, output_dict=True)["1.0"]["recall"]
        f1 = classification_report(y_true, y_pred, output_dict=True)["1.0"]["f1-score"]
        accuracy = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        
        #results
        print(f"                {model_name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"Confusion Matrix:\n{cm}\n")

#Evaluate LR and NB
models_predictions = {
    "Logistic Regression": lr_predictions,
    "Naive Bayes": nb_predictions,
}

evaluate_models(models_predictions)


# COMMAND ----------

# DBTITLE 1,Confusion matrix for LR
sns.heatmap(confusion_matrix(lr_predictions.select("label", "prediction").toPandas()["label"],
                             lr_predictions.select("label", "prediction").toPandas()["prediction"]),
            annot=True, fmt="d", cmap="Blues")
plt.title("LR Confusion Matrix")
plt.show()

# COMMAND ----------

# DBTITLE 1,Confusion matrix for NB
sns.heatmap(confusion_matrix(nb_predictions.select("label", "prediction").toPandas()["label"],
                             nb_predictions.select("label", "prediction").toPandas()["prediction"]),
            annot=True, fmt="d", cmap="Greens")
plt.title("NB Confusion Matrix")
plt.show()

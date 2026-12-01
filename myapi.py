from transformers import pipeline

class API:

    def __init__(self):
        self.sentiment_pipeline = pipeline("sentiment-analysis")

    def sentiment_analysis(self, text):
        result = self.sentiment_pipeline(text)

        return {
            'sentiment': {
                result[0]['label']: result[0]['score']
            }
        }
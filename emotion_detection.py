
"""
Emotion detection module using the IBM Watson NLP service.
"""

import requests


def emotion_detector(text_to_analyze):
    """
    Detect emotions in the supplied text and return emotion scores.
    """

    url = (
        "https://sn-watson-emotion.labs.skills.network/"
        "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
    )

    headers = {
        "grpc-metadata-mm-model-id":
            "emotion_aggregated-workflow_lang_en_stock"
    }

    empty_result = {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None
    }

    try:
        response = requests.post(
            url,
            json={"raw_document": {"text": text_to_analyze}},
            headers=headers,
            timeout=15
        )

        if response.status_code == 400:
            return empty_result

        if response.status_code != 200:
            return empty_result

        result = response.json()
        emotions = result["emotionPredictions"][0]["emotion"]

        dominant_emotion = max(emotions, key=emotions.get)

        return {
            "anger": emotions["anger"],
            "disgust": emotions["disgust"],
            "fear": emotions["fear"],
            "joy": emotions["joy"],
            "sadness": emotions["sadness"],
            "dominant_emotion": dominant_emotion
        }

    except (requests.exceptions.RequestException, KeyError,
            IndexError, TypeError, ValueError):
        return empty_result

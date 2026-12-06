import unittest
from unittest.mock import patch, Mock
from EmotionDetection import emotion_detector


class TestEmotionDetector(unittest.TestCase):

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_emotion_detector(self, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "emotionPredictions": [{
                "emotion": {
                    "anger": 0.1,
                    "disgust": 0.1,
                    "fear": 0.1,
                    "joy": 0.6,
                    "sadness": 0.1
                }
            }]
        }

        mock_post.return_value = mock_response

        result = emotion_detector("I am glad this happened")

        self.assertEqual(result["dominant_emotion"], "joy")
        self.assertEqual(result["joy"], 0.6)


if __name__ == "__main__":
    unittest.main()
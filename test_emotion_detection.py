import unittest
from unittest.mock import patch, Mock
from EmotionDetection import emotion_detector


class TestEmotionDetector(unittest.TestCase):

    def check_emotion(self, dominant):
        emotions = {
            "anger": 0.1,
            "disgust": 0.1,
            "fear": 0.1,
            "joy": 0.1,
            "sadness": 0.1
        }
        emotions[dominant] = 0.6

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "emotionPredictions": [{
                "emotion": emotions
            }]
        }

        with patch(
            "EmotionDetection.emotion_detection.requests.post",
            return_value=mock_response
        ):
            result = emotion_detector("Test emotion")

        self.assertEqual(result["dominant_emotion"], dominant)
        self.assertEqual(result[dominant], 0.6)

    def test_anger(self):
        self.check_emotion("anger")

    def test_disgust(self):
        self.check_emotion("disgust")

    def test_fear(self):
        self.check_emotion("fear")

    def test_joy(self):
        self.check_emotion("joy")

    def test_sadness(self):
        self.check_emotion("sadness")


if __name__ == "__main__":
    unittest.main()

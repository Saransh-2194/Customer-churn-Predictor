import unittest

import pandas as pd

from preprocessing import encode_features


class TestPreprocessing(unittest.TestCase):
    def test_encode_features_maps_values(self):
        df = pd.DataFrame(
            [
                {
                    "gender": "Female",
                    "SeniorCitizen": 1,
                    "Partner": "Yes",
                    "Dependents": "No",
                    "tenure": 5,
                    "PhoneService": "Yes",
                    "MultipleLines": "No",
                    "InternetService": "DSL",
                    "OnlineSecurity": "Yes",
                    "OnlineBackup": "No",
                    "DeviceProtection": "Yes",
                    "TechSupport": "No",
                    "StreamingTV": "Yes",
                    "StreamingMovies": "No",
                    "Contract": "One year",
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": "Mailed check",
                    "MonthlyCharges": 70.5,
                    "TotalCharges": 350.0,
                    "Churn": "No",
                }
            ]
        )

        encoded = encode_features(df)

        self.assertEqual(encoded.loc[0, "gender"], 1)
        self.assertEqual(encoded.loc[0, "Partner"], 1)
        self.assertEqual(encoded.loc[0, "Dependents"], 0)
        self.assertEqual(encoded.loc[0, "PhoneService"], 1)
        self.assertEqual(encoded.loc[0, "PaperlessBilling"], 1)
        self.assertEqual(encoded.loc[0, "Churn"], 0)
        self.assertEqual(encoded.loc[0, "PaymentMethod"], 1)

        self.assertFalse(encoded.isnull().any().any())


if __name__ == "__main__":
    unittest.main()


    features = list(model.feature_names_in_)

    metrics, predictions = evaluate_regression(
        model,
        test_df[features],
        test_df["flow"],
    )
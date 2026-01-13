function X_normalized = normalizeData(X,X_min, X_max)

    % Apply the normalization formula
    X_normalized = (X - X_min) / (X_max - X_min);
end

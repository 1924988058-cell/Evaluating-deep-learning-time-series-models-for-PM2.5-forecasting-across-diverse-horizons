function metrics = calculate_metrics(data)
    % Calculate R², RMSE%, and MAE% for actual vs predicted values.
    % Percentages are relative to the mean of actual values.
    %
    % Input:
    %   data - Nx2 matrix where first column is actual values, second is predicted
    %
    % Output:
    %   metrics - Structure containing R², RMSE_percent, and MAE_percent

    % Extract actual and predicted values
    actual = data(:, 1);
    predicted = data(:, 2);

    % Calculate mean of actual values
    mean_actual = mean(actual);

    % Calculate R²
    ss_total = sum((actual - mean_actual).^2);
    ss_residual = sum((actual - predicted).^2);
    if ss_total == 0
        r2 = NaN;
    else
        r2 = 1 - (ss_residual / ss_total);
    end

    % Calculate RMSE
    rmse = sqrt(mean((actual - predicted).^2));
    if mean_actual == 0
        rmse_percent = NaN;
    else
        rmse_percent = (rmse / mean_actual) * 100;
    end

    % Calculate MAE
    mae = mean(abs(actual - predicted));
    if mean_actual == 0
        mae_percent = NaN;
    else
        mae_percent = (mae / mean_actual) * 100;
    end

    % Store results in a structure
    metrics = struct('R2', r2, 'RMSE_percent', rmse_percent, 'MAE_percent', mae_percent);
end
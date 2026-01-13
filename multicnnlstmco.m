% 1. 加载训练和测试数据（保持不变）
data_2023 = readmatrix('2023年数据.xlsx');
data_2024 = readmatrix('24年9月.xlsx');
data_path = 'D:\PM25预测SCI\程序\';

% 2. 提取特征和目标（移除CO和NO2，只保留气象特征）
X_train = data_2023(:, 2); 
Y_train = data_2023(:, 6);
X_test = data_2024(:, 2);  
Y_test = data_2024(:, 6);

% 3. 数据归一化处理（保持不变）
normalizeData = @(x) (x - min(x)) ./ (max(x) - min(x));
denormalizeData = @(x_norm, x_min, x_max) x_norm .* (x_max - x_min) + x_min;

X_train_norm = zeros(size(X_train));
for i = 1:size(X_train, 2)
    X_train_norm(:, i) = normalizeData(X_train(:, i));
end
Y_train_norm = normalizeData(Y_train);

X_test_norm = zeros(size(X_test));
for i = 1:size(X_test, 2)
    X_test_norm(:, i) = (X_test(:, i) - min(X_train(:, i))) ./ ...
                       (max(X_train(:, i)) - min(X_train(:, i)));
end
Y_test_norm = (Y_test - min(Y_train)) / (max(Y_train) - min(Y_train));

% 4. 创建带有lookback窗口的数据集（调整lookback窗口大小）
lookback = 7; % 从7增加到10（尝试5-14之间的值）
num_train_samples = length(Y_train_norm) - lookback;
X_train_seq = cell(num_train_samples, 1);
Y_train_seq = zeros(num_train_samples, 1);

for i = 1:num_train_samples
    X_sample = [Y_train_norm(i:i + lookback - 1)'; ...
                X_train_norm(i:i + lookback - 1, :)'];
    X_train_seq{i} = X_sample;
    Y_train_seq(i) = Y_train_norm(i + lookback);
end

% 验证数据（保持不变）
val_ratio = 0.2;
num_val = floor(num_train_samples * val_ratio);
X_val_seq = X_train_seq(1:num_val);
Y_val_seq = Y_train_seq(1:num_val);
X_train_seq = X_train_seq(num_val+1:end);
Y_train_seq = Y_train_seq(num_val+1:end);

% 5. 定义CNN-LSTM网络结构（调整输入大小）
inputSize = size(X_train, 2) + 1;  
numFilters = 32;
filterSize = [2, 1];
numHiddenUnits = 96;

% 调整网络结构，增加dropout层防止过拟合
layers = [ ...
    sequenceInputLayer([inputSize lookback])
    convolution2dLayer(filterSize, numFilters, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    % 移除第一个dropout层
    flattenLayer
    lstmLayer(numHiddenUnits, 'OutputMode', 'last')
    dropoutLayer(0.1) % 减少dropout比例
    fullyConnectedLayer(1)
    regressionLayer];

% 6. 设置训练参数（优化训练参数）
options = trainingOptions('adam', ...
    'MaxEpochs', 250, ... % 从350减少到250
    'MiniBatchSize', 24, ... % 从32减少到24
    'InitialLearnRate', 0.0003, ... % 从0.0005降低到0.0003
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.6, ... % 从0.5增加到0.6
    'LearnRateDropPeriod', 15, ... % 从20减少到15
    'ValidationData', {X_val_seq, Y_val_seq}, ...
    'ValidationFrequency', 30, ...
    'Verbose', 1, ...
    'Plots', 'none', ...
    'Shuffle', 'every-epoch', ...
    'L2Regularization', 0.0005, ... % 从0.002大幅降低
    'GradientThreshold', 1);

% 7. 训练CNN-LSTM模型（保持不变）
net = trainNetwork(X_train_seq, Y_train_seq, layers, options);

% 8. 准备测试数据（保持不变）
num_test_samples = length(Y_test_norm) - lookback;
X_test_seq = cell(num_test_samples, 1);
Y_test_actual = zeros(num_test_samples, 1);

for i = 1:num_test_samples
    X_sample = [Y_test_norm(i:i + lookback - 1)'; ...
                X_test_norm(i:i + lookback - 1, :)'];
    X_test_seq{i} = X_sample;
    Y_test_actual(i) = Y_test(i + lookback);
end

% 9. 使用模型进行预测（保持不变）
Y_pred_norm = predict(net, X_test_seq);
Y_pred = denormalizeData(Y_pred_norm, min(Y_train), max(Y_train));

% 10. 计算评价指标（保持不变）
MAE = mean(abs(Y_pred - Y_test_actual));
RMSE = sqrt(mean((Y_pred - Y_test_actual).^2));
SS_res = sum((Y_test_actual - Y_pred).^2);
SS_tot = sum((Y_test_actual - mean(Y_test_actual)).^2);
R2 = 1 - (SS_res / SS_tot);

fprintf('优化后模型评价指标:\n');
fprintf('MAE: %.4f\n', MAE);
fprintf('RMSE: %.4f\n', RMSE);
fprintf('R²: %.4f\n', R2);

% 11. 保存预测结果（修改文件名以反映模型变化）
results = [Y_pred, Y_test_actual];
writematrix(results, [data_path 'optimized_pred_cnnlstm24年9月表格里面再调试.xlsx']);
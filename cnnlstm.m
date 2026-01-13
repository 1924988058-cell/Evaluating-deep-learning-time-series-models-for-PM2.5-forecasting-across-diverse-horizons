% 设置随机种子，确保结果可重复
rng(42);  % 可以选择任意正整数作为种子
% 1. 加载数据
data2023 = readmatrix('2023年数据.xlsx');
pm25_data_2023 = data2023(:, 5);  % 2023 年PM2.5数据（训练集）

data2024 = readmatrix('每月数据.xlsx','Sheet','1');
pm25_data_2024 = data2024(:, 5);  % 2024 年PM2.5数据（测试集）

pm25_data=[pm25_data_2023;pm25_data_2024];
% 2. 归一化处理
Y_train_pm_norm = normalizeData(pm25_data_2023,min(pm25_data),max(pm25_data));  % 训练集PM2.5归一化
Y_test_pm_norm = normalizeData(pm25_data_2024,min(pm25_data),max(pm25_data));   % 测试集PM2.5归一化

% 3. 设置滑动窗口大小
look_back = 7;  % 使用过去7天的数据来预测下一天

% 初始化训练数据
num_train_samples = length(Y_train_pm_norm) - look_back;
X_train = cell(num_train_samples, 1);  % 使用 cell 数组存储每个样本的序列
Y_train = zeros(num_train_samples, 1); % 目标值

% 填充训练数据
for i = 1:num_train_samples
    % 每个样本的输入为 [7天]，转置为 [1 × 7天]
    X_sample = Y_train_pm_norm(i:i + look_back - 1)';
    X_train{i} = X_sample;  % 存储到 cell 数组中
    Y_train(i) = Y_train_pm_norm(i + look_back);  % 存储目标值
end

% 5. 定义 CNN-LSTM 网络结构
inputSize = 1;  % 每个时间步的特征数（单变量）
numFilters = 16;  % 卷积核数量
filterSize = 5;   % 卷积核大小
numHiddenUnits = 100;  % LSTM 隐藏单元数量
outputSize = 1;  % 输出层大小


layers = [ ...
    sequenceInputLayer([inputSize look_back])

    % 单卷积层（保持32个卷积核）
    convolution2dLayer(filterSize, numFilters, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    dropoutLayer(0.3)  % 添加Dropout层

    flattenLayer

    % LSTM层结构
    lstmLayer(numHiddenUnits, 'OutputMode', 'Last')
    dropoutLayer(0.3)  % 层间Dropout


    % 增强全连接层
    fullyConnectedLayer(outputSize, 'WeightL2Factor', 0.01)
    regressionLayer];


% 5. 设置训练参数
options = trainingOptions('adam', ...
    'MaxEpochs', 100, ...
    'MiniBatchSize', 16, ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', 0.005, ...
    'LearnRateSchedule', 'piecewise', ...
    'L2Regularization', 0.005, ...
    'LearnRateDropFactor', 0.2, ...
    'LearnRateDropPeriod', 30, ...
    'Verbose', 0, ...
    'Plots', 'none');

% 6. 训练 LSTM 模型
net = trainNetwork(X_train, Y_train, layers, options);

% 准备测试数据
num_test_samples = length(Y_test_pm_norm) - look_back;
X_test = cell(num_test_samples, 1);  % 使用 cell 数组存储测试数据

for i = 1:num_test_samples
    % 每个测试样本为 [1 × 7] 的矩阵
    X_sample = Y_test_pm_norm(i:i + look_back - 1)';
    X_test{i} = X_sample;
end

% 7. 使用训练好的模型进行预测
Y_pred_norm = predict(net, X_test);  % 预测 PM2.5 的归一化值

% 8. 反归一化预测结果
Y_pred = denormalizeData(Y_pred_norm, min(pm25_data), max(pm25_data));

% % 9. 保存预测结果
% Y = [Y_pred, pm25_data_2024(look_back + 1:end)];  % 合并预测值与实际值
% writematrix(Y, 'pred-lstm.xlsx');



% 9. 计算测试集的 R²、RMSE、RMSE%、MAE、MAE%
y_true_test = pm25_data_2024(look_back + 1:end); % 测试集实际值
y_pred_test = Y_pred; % 测试集预测值

% 确保维度一致
y_pred_test = squeeze(y_pred_test); % 移除多余维度（若有）

% R²
y_mean_test = mean(y_true_test);
SS_tot_test = sum((y_true_test - y_mean_test).^2);
SS_res_test = sum((y_true_test - y_pred_test).^2);
R2_test = 1 - SS_res_test / SS_tot_test;

% RMSE 和 RMSE%
RMSE_test = sqrt(mean((y_pred_test - y_true_test).^2));
RMSE_percent_test = (RMSE_test / y_mean_test) * 100;

% MAE 和 MAE%
MAE_test = mean(abs(y_pred_test - y_true_test));
MAE_percent_test = (MAE_test / y_mean_test) * 100;



% 10. 保存测试集预测结果（修改已有代码）
Y_test_table = table(y_true_test, y_pred_test, ...
    'VariableNames', {'True_Value', 'Pred_Value'});
writetable(Y_test_table, 'pred-cnnlstm23.12终.xlsx');

% 11. 保存测试集评估指标
metrics_test = table(R2_test, RMSE_percent_test,MAE_percent_test, ...
    'VariableNames', {'R2  ', 'RMSE %', 'MAE %'});
% writetable(metrics_test, 'metrics-cnnlstm.xlsx');

% 12. 计算训练集的 R²、RMSE、RMSE%、MAE、MAE%
% 使用训练好的模型对训练集进行预测
Y_train_pred_norm = predict(net, X_train); % 训练集归一化预测值

% 反归一化训练集预测结果
Y_train_pred = denormalizeData(Y_train_pred_norm, min(pm25_data), max(pm25_data));

% 训练集实际值
y_true_train = pm25_data_2023(look_back + 1:end);
y_pred_train = Y_train_pred;

% 确保维度一致
y_pred_train = squeeze(y_pred_train); % 移除多余维度（若有）

% R²
y_mean_train = mean(y_true_train);
SS_tot_train = sum((y_true_train - y_mean_train).^2);
SS_res_train = sum((y_true_train - y_pred_train).^2);
R2_train = 1 - SS_res_train / SS_tot_train;

% RMSE 和 RMSE%
RMSE_train = sqrt(mean((y_pred_train - y_true_train).^2));
RMSE_percent_train = (RMSE_train / y_mean_train) * 100;

% MAE 和 MAE%
MAE_train = mean(abs(y_pred_train - y_true_train));
MAE_percent_train = (MAE_train / y_mean_train) * 100;

% 输出训练集评估指标
fprintf('训练集评估指标：\n');
fprintf('R²: %.4f\n', R2_train);
fprintf('RMSE: %.4f (%.2f%% of mean)\n', RMSE_train, RMSE_percent_train);
fprintf('MAE: %.4f (%.2f%% of mean)\n', MAE_train, MAE_percent_train);

% 输出测试集评估指标
fprintf('测试集评估指标：\n');
fprintf('R²: %.4f\n', R2_test);
fprintf('RMSE: %.4f (%.2f%% of mean)\n', RMSE_test, RMSE_percent_test);
fprintf('MAE: %.4f (%.2f%% of mean)\n', MAE_test, MAE_percent_test);

% % 13. 保存训练集预测结果
% Y_train_table = table(y_true_train, y_pred_train, ...
%     'VariableNames', {'True_Value', 'Pred_Value'});
% writetable(Y_train_table, 'pred-cnnlstm-train.xlsx');

% 14. 保存训练集评估指标
metrics_train = table(R2_train, RMSE_percent_train, MAE_percent_train, ...
    'VariableNames', {'R2  ', 'RMSE %', 'MAE %'});
% writetable(metrics_train, 'metrics-cnnlstm-train.xlsx');

% 写入同一个 Excel 文件的不同工作表
writetable(metrics_train, 'metrics-cnnlstm24.1终.xlsx', 'Sheet', 'Train Metrics');
writetable(metrics_test, 'metrics-cnnlstm24.1终.xlsx', 'Sheet', 'Test Metrics');
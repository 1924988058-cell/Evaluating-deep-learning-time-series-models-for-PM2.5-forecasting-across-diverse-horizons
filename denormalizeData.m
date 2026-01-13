function X_original = denormalizeData(X_normalized, X_min, X_max)
    % 确保 X_min 和 X_max 是行向量 [1 × 特征数]
    X_min = X_min(:)';  
    X_max = X_max(:)';  
    
    % 使用逐元素乘法和加法进行反归一化
    X_original = X_normalized .* (X_max - X_min) + X_min;
end

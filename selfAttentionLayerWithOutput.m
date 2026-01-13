% 创建自定义注意力层，用于输出注意力权重
classdef selfAttentionLayerWithOutput < nnet.layer.Layer
    properties
        NumHeads
        NumKeyChannels
        AttentionMask
    end
    
    properties (Learnable)
        Weights
    end
    
    methods
        function layer = selfAttentionLayerWithOutput(numHeads, numKeyChannels, varargin)
            layer.Name = 'selfAttentionWithOutput';
            layer.NumHeads = numHeads;
            layer.NumKeyChannels = numKeyChannels;
            
            % 解析输入参数
            p = inputParser;
            addParameter(p, 'AttentionMask', 'none');
            parse(p, varargin{:});
            layer.AttentionMask = p.Results.AttentionMask;
            
            % 初始化权重
            layer.Weights = randn(3 * numKeyChannels, numKeyChannels) * 0.01;
        end
        
        function [Z, attentionWeights] = predict(layer, X)
            % 实现注意力机制并返回注意力权重
            [~, sequenceLength] = size(X);
            
            % 计算查询、键、值
            W = layer.Weights;
            Q = W(1:layer.NumKeyChannels, :) * X;
            K = W(layer.NumKeyChannels+1:2*layer.NumKeyChannels, :) * X;
            V = W(2*layer.NumKeyChannels+1:end, :) * X;
            
            % 计算注意力分数
            attentionScores = Q' * K / sqrt(layer.NumKeyChannels);
            
            % 应用因果掩码（如果需要）
            if strcmp(layer.AttentionMask, 'causal')
                mask = tril(ones(sequenceLength));
                attentionScores = attentionScores .* mask - 1e9 * (1 - mask);
            end
            
            % 计算注意力权重
            attentionWeights = softmax(attentionScores, 'DataFormat', 'CS');
            
            % 应用注意力权重到值
            Z = V * attentionWeights;
        end
    end
end
% 创建可以提取注意力权重的自定义层
classdef attentionWeightExtractor < nnet.layer.Layer
    methods
        function layer = attentionWeightExtractor(args)
            arguments
                args.Name = 'attentionWeightExtractor'
            end
            layer.Name = args.Name;
            layer.Description = "Extract attention weights from self-attention layer";
        end
        
        function [Z, attentionWeights] = predict(layer, X)
            % X 的维度: [numFeatures, sequenceLength, numHeads, batchSize]
            
            % 计算注意力权重 (简化版，实际应根据您的selfAttentionLayer实现调整)
            attentionWeights = softmax(mean(X, 3), 'DataFormat', 'CS'); % 假设X已经是QK^T/sqrt(d_k)
            
            % 返回原始输入（不改变数据流）
            Z = X;
        end
    end
end
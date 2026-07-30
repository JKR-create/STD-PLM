from typing import Iterator, Mapping
import torch
import torch.nn as nn
from typing import Any, Dict, Optional, Tuple, Union
from utils.utils import norm_Adj, lap_eig, topological_sort
from model.sandglassAttn import SAG
import numpy as np
from model.position import PositionalEncoding


class NodeHorizonComplementaryFusion(nn.Module):
    """Fuse complementary forecasts with validation-calibrated node-horizon bias."""

    def __init__(
        self,
        node_count,
        output_len,
        output_dim=1,
        candidate_weight=0.5,
        node_horizon_bias=None,
    ):
        super().__init__()
        if not 0.0 <= candidate_weight <= 1.0:
            raise ValueError("candidate_weight must be between 0 and 1")
        output_size = output_len * output_dim
        self.register_buffer(
            "candidate_weight", torch.tensor(float(candidate_weight), dtype=torch.float32)
        )
        if node_horizon_bias is None:
            node_horizon_bias = torch.zeros(1, node_count, output_size)
        else:
            node_horizon_bias = torch.as_tensor(node_horizon_bias, dtype=torch.float32)
            node_horizon_bias = node_horizon_bias.reshape(1, node_count, output_size)
        self.register_buffer("node_horizon_bias", node_horizon_bias)

    def forward(self, baseline_prediction, candidate_prediction):
        if baseline_prediction.shape != candidate_prediction.shape:
            raise ValueError("Complementary predictions must have the same shape")
        if baseline_prediction.shape[1:] != self.node_horizon_bias.shape[1:]:
            raise ValueError("Prediction shape does not match calibration shape")
        fused = baseline_prediction + self.candidate_weight * (
            candidate_prediction - baseline_prediction
        )
        return fused + self.node_horizon_bias


class ComplementaryDualPathModel(nn.Module):
    """Run vanilla and adaptive multi-scale paths before calibrated fusion."""

    def __init__(self, baseline_path, multiscale_path, fusion):
        super().__init__()
        self.baseline_path = baseline_path
        self.multiscale_path = multiscale_path
        self.fusion = fusion

    def forward(self, *args, **kwargs):
        baseline_prediction, baseline_losses = self.baseline_path(*args, **kwargs)
        multiscale_prediction, multiscale_losses = self.multiscale_path(*args, **kwargs)
        prediction = self.fusion(baseline_prediction, multiscale_prediction)
        return prediction, list(baseline_losses) + list(multiscale_losses)


class DecodingLayer(nn.Module):

    def __init__(self, input_dim ,emb_dim, output_dim):
        super().__init__()

        hidden_size = (emb_dim+output_dim)*2//3
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim),
        )
        #nn.Linear(in_features=input_dim,out_features=output_dim)
        
    def forward(self, llm_hidden):

        out = self.fc(llm_hidden)

        return out


class MultiScaleResidualDecoder(nn.Module):
    """Refine forecasts from short-, medium-, and full-history traffic states."""

    def __init__(
        self,
        sample_len,
        input_dim,
        output_len,
        output_dim,
        dropout=0.0,
        hidden_dim=96,
    ):
        super().__init__()
        if sample_len < 6:
            raise ValueError("MultiScaleResidualDecoder requires sample_len >= 6")

        self.sample_len = sample_len
        self.input_dim = input_dim
        feature_dim = input_dim * 6
        self.residual_mlp = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_len * output_dim),
        )
        self.horizon_gate = nn.Parameter(torch.zeros(1, 1, output_len * output_dim))

        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

    def forward(self, base_prediction, history):
        batch_size, node_count, _ = history.shape
        sequence = history.view(
            batch_size, node_count, self.sample_len, self.input_dim
        )
        recent = sequence[:, :, -1, :]
        mean_3 = sequence[:, :, -3:, :].mean(dim=2)
        mean_6 = sequence[:, :, -6:, :].mean(dim=2)
        mean_all = sequence.mean(dim=2)
        local_residual = recent - mean_3
        medium_trend = mean_3 - mean_6
        features = torch.concat(
            (recent, mean_3, mean_6, mean_all, local_residual, medium_trend), dim=-1
        )
        residual = self.residual_mlp(features)
        return base_prediction + torch.sigmoid(self.horizon_gate) * residual

class TimeEmbedding(nn.Module):

    def __init__(self,t_dim):
        super().__init__()

        #self.hour_embedding = nn.Embedding(num_embeddings=24,embedding_dim=t_dim)
        self.day_embedding = nn.Embedding(num_embeddings=288,embedding_dim=t_dim)
        self.week_embedding = nn.Embedding(num_embeddings=7,embedding_dim=t_dim)

    def forward(self,TE):

        # TE (B,T,5)

        B,T,_ = TE.shape

        week = (TE[...,2].to(torch.long) % 7).view(B*T,-1)
        hour = (TE[...,3].to(torch.long) % 24).view(B*T,-1)
        minute = (TE[...,4].to(torch.long) % 60).view(B*T,-1)

        DE = self.day_embedding((hour*60+minute)//5)
        #HE = self.hour_embedding(hour)
        WE = self.week_embedding(week)

        te = torch.concat((DE,WE),dim=-1).view(B,T,-1)

        return te


class NodeEmbedding(nn.Module):
    def __init__(self, adj_mx, node_emb_dim, k = 16, dropout = 0 ):
        super().__init__()
        N,_ = adj_mx.shape
        self.k = k

        self.setadj(adj_mx=adj_mx)

        self.fc = nn.Linear(in_features=k,out_features=node_emb_dim)

    def forward(self):

        node_emgedding = self.fc(self.lap_eigvec)

        return node_emgedding
    
    def setadj(self,adj_mx):
        N,_ = adj_mx.shape

        self.adj_mx = adj_mx

        eigvec, eigval = lap_eig(self.adj_mx)
        k = self.k
        if k>N:
            eigvec = np.concatenate((eigvec, np.zeros(N,k-N)), dim = -1)
            eigval = np.concatenate((eigval, np.zeros(k-N)), dim = -1)
        
        ind = np.abs(eigval).argsort(axis=0)[::-1][:k]

        eigvec = eigvec[:, ind]        

        if hasattr(self,'lap_eigvec'):
            self.lap_eigvec = torch.tensor(eigvec).float()
        else :
            self.register_buffer('lap_eigvec', torch.tensor(eigvec).float())
    
class Time2Token(nn.Module):
    def __init__(self,sample_len, features, emb_dim, tim_dim, dropout):
        super().__init__()
        
        self.sample_len = sample_len

        in_features =  sample_len*features*2 + tim_dim
        hidden_size = (in_features + emb_dim)*2//3
        self.fc_state = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, emb_dim),
        )

        input_dim = tim_dim + (sample_len-1)*features*2
        hidden_size = (input_dim+emb_dim)*2//3
        self.fc_grad = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, emb_dim),
        )        

        self.ln = nn.LayerNorm(emb_dim)

    def forward(self,x,te,mask):
        # te(B,T,tim_dim)

        B,N,TF = x.shape

        x = x.view(B,N,self.sample_len,-1) #B,N,T,F
        x = torch.concat((x,mask.view(B,N,self.sample_len,-1)),dim=-1)
        x = x.mean(dim=1) #B,T,F

        state = x.view(B,1,-1)
        state = torch.concat((state,te[:,-1:,:]),dim=-1)#(B,1,TF+tim_dim)
        state = self.fc_state(state)

        grad = (x[:,1:,:] - x[:,:-1,:]).view(B,1,-1)#(B,1,(T-1)F)
        grad = torch.concat((grad,te[:,-1:,:]),dim=-1)#(B,1,(T-1)F+tim_dim)
        grad = self.fc_grad(grad)

        out = torch.concat((state,grad),dim=1)

        out = self.ln(out)

        return out


class Node2Token(nn.Module):
    def __init__(self,sample_len, features, node_emb_dim, emb_dim, tim_dim, dropout, use_node_embedding):
        super().__init__()

        in_features = sample_len*features*2
        
        self.use_node_embedding = use_node_embedding

        state_features =  tim_dim
        if use_node_embedding:
            state_features += node_emb_dim

        self.fc1 = nn.Sequential(
            nn.Linear(in_features, emb_dim),
        )
        
        hidden_size = node_emb_dim
        self.state_fc = nn.Sequential(
            nn.Linear(state_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size,emb_dim),
        )

        self.mask_token = nn.Linear(in_features=sample_len*features,out_features=emb_dim)

        self.ln = nn.LayerNorm(emb_dim)

    def forward(self,x,te,ne,mask):
        #te(B,T,tim_dim)  ne(N,node_emb_dim) mask(B,T,N,F)
        B,N,TF = x.shape

        mask = mask.permute(0,2,1,3).contiguous().view(B,N,-1) #(B,N,TF)
        x = torch.concat((x,mask),dim=-1)

        state = te[:,-1:,:].repeat(1,N,1)
        if self.use_node_embedding:
            ne = torch.unsqueeze(ne,dim=0).repeat(B,1,1)
            state = torch.concat((state,ne),dim=-1)
        state = self.state_fc(state)

        x = self.fc1(x) #B,N,D
        x += self.mask_token(mask) #test

        out = state + x

        out = self.ln(out)

        return out


class AdaptiveNodeTimeTokenizer(nn.Module):
    def __init__(self, sample_len, features, node_emb_dim, emb_dim, tim_dim, dropout, use_node_embedding):
        super().__init__()

        in_features = sample_len * features * 2
        self.use_node_embedding = use_node_embedding

        identity_features = tim_dim
        if use_node_embedding:
            identity_features += node_emb_dim

        self.traffic_fc = nn.Sequential(
            nn.Linear(in_features, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
        )
        self.identity_fc = nn.Sequential(
            nn.Linear(identity_features, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
        )

        fusion_dim = emb_dim * 3
        self.gate_fc = nn.Linear(fusion_dim, emb_dim)
        self.delta_fc = nn.Sequential(
            nn.Linear(fusion_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
        )
        self.residual_bias = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.last_gate = None

        nn.init.constant_(self.gate_fc.bias, -2.0)
        nn.init.zeros_(self.delta_fc[-1].weight)
        nn.init.zeros_(self.delta_fc[-1].bias)

    def forward(self, base_token, x, te, ne, mask):
        B, N, _ = x.shape

        mask = mask.permute(0, 2, 1, 3).contiguous().view(B, N, -1)
        traffic_state = torch.concat((x, mask), dim=-1)
        traffic_token = self.traffic_fc(traffic_state)

        identity_state = te[:, -1:, :].repeat(1, N, 1)
        if self.use_node_embedding:
            ne = torch.unsqueeze(ne, dim=0).repeat(B, 1, 1)
            identity_state = torch.concat((identity_state, ne), dim=-1)
        identity_token = self.identity_fc(identity_state)

        fusion = torch.concat((base_token, traffic_token, identity_token), dim=-1)
        gate = torch.sigmoid(self.gate_fc(fusion))
        delta = self.delta_fc(fusion) + self.residual_bias
        self.last_gate = gate

        return base_token + gate * delta


class STALLM(nn.Module):
    def __init__(self,basemodel,sample_len, output_len,\
                 input_dim , output_dim , 
                  node_emb_dim , sag_dim, sag_tokens, \
                 adj_mx = None, dis_mx = None , use_node_embedding = True,\
                 use_timetoken = True, use_sandglassAttn = True, \
                 dropout = 0, trunc_k = 16, t_dim = 64,wo_conloss=False,
                 use_adaptive_node_time_token=False,
                 use_multiscale_residual_decoder=False):
        super().__init__()

        self.topological_sort_node = True

        tim_dim = t_dim *2 #hour,week    

        self.setadj(adj_mx,dis_mx)

        self.output_dim = output_dim
        self.input_dim = input_dim

        self.emb_dim = basemodel.emb_dim
        self.basemodel = basemodel

        self.sample_len = sample_len
        self.output_len = output_len
        self.sag_tokens = sag_tokens
        self.use_multiscale_residual_decoder = use_multiscale_residual_decoder
        if use_multiscale_residual_decoder:
            self.multiscaleResidualDecoder = MultiScaleResidualDecoder(
                sample_len=sample_len,
                input_dim=input_dim,
                output_len=output_len,
                output_dim=output_dim,
                dropout=dropout,
            )


        self.use_sandglassAttn = use_sandglassAttn
        if use_sandglassAttn:
            self.wo_conloss = wo_conloss
            self.sandglassAttn = SAG(sag_dim=sag_dim, sag_tokens=sag_tokens, emb_dim=self.emb_dim, sample_len=sample_len, features=input_dim ,dropout=dropout)


        self.spatialTokenizer =  Node2Token(sample_len=sample_len,features=input_dim,node_emb_dim=node_emb_dim,\
                                            emb_dim=self.emb_dim, \
                                            tim_dim=tim_dim,dropout=dropout,use_node_embedding=use_node_embedding)

        self.use_adaptive_node_time_token = use_adaptive_node_time_token
        if use_adaptive_node_time_token:
            self.adaptiveNodeTimeTokenizer = AdaptiveNodeTimeTokenizer(
                sample_len=sample_len,
                features=input_dim,
                node_emb_dim=node_emb_dim,
                emb_dim=self.emb_dim,
                tim_dim=tim_dim,
                dropout=dropout,
                use_node_embedding=use_node_embedding,
            )

        self.out_mlp = DecodingLayer(input_dim=output_dim*sample_len, \
                                     emb_dim=self.emb_dim, \
                                     output_dim=output_dim*output_len)

        self.timeembedding = TimeEmbedding(t_dim=t_dim)

        self.use_node_embedding = use_node_embedding
        if use_node_embedding:
            self.node_embd_layer = NodeEmbedding(adj_mx=adj_mx,node_emb_dim=node_emb_dim, k=trunc_k, dropout=dropout)

        self.use_timetoken = use_timetoken
        if use_timetoken:
            self.timeTokenizer = Time2Token(sample_len=sample_len,features=input_dim,\
                                            emb_dim=self.emb_dim, \
                                            tim_dim=tim_dim,dropout=dropout)
        
        self.layer_norm = nn.LayerNorm(self.emb_dim)


    def forward(self,x:torch.FloatTensor,timestamp:torch.Tensor,prompt_prefix:Optional[torch.LongTensor],mask:torch.LongTensor):
        other_loss = []

        # timestamp (B,T,4)
        timestamp = timestamp[:,:self.sample_len,:]

        B,N,TF = x.shape #(Batch,N,T*features)
        # emb of time
        te = self.timeembedding(timestamp) #(B,T,tim_dim)
        # emb of nodes
        if self.use_node_embedding:
            ne = self.node_embd_layer()
        else:
            ne = None

        # spatial token
        spatial_token = self.spatialTokenizer(x,te,ne,mask)
        if self.use_adaptive_node_time_token:
            spatial_token = self.adaptiveNodeTimeTokenizer(spatial_token, x, te, ne, mask)
        if self.topological_sort_node:
            spatial_token = spatial_token[:,self.node_order,:]

        # spatial -> sandglassAttn
        st_embedding = spatial_token
        s_num = N
        if self.use_sandglassAttn:
            s_num = self.sag_tokens
            st_embedding,attn_weights = self.sandglassAttn.encode(st_embedding) #(B,N',D) #attn_weights(B,N',N)
            if not self.wo_conloss:
                scale = attn_weights.sum(dim=1)#(B,N)

                sag_score = torch.einsum('bmn,bhn->bhm',self.adj_mx[None,:,:],attn_weights)
                other_loss.append(-((sag_score*attn_weights-attn_weights*attn_weights)).sum(dim=2).mean()*10)

                Dirichlet = torch.distributions.dirichlet.Dirichlet(self.alpha)
                other_loss.append(-Dirichlet.log_prob(torch.softmax(scale,dim=-1)).sum())

        if self.use_timetoken:
            time_tokens = self.timeTokenizer(x,te,mask)
            time_tokens_idx = st_embedding.shape[1]
            st_embedding = torch.concat([time_tokens,st_embedding],dim=1)

        if prompt_prefix is not None:
            prompt_len,_ = prompt_prefix.shape
            prompt_embedding = self.basemodel.getembedding(prompt_prefix).view(1,prompt_len,-1)
            prompt_embedding = prompt_embedding.repeat(B,1,1)
            st_embedding = torch.concat([prompt_embedding,st_embedding],dim=1)

        hidden_state = st_embedding

        hidden_state = self.basemodel(hidden_state)
        s_state = hidden_state[:,-s_num:,:]


        if self.use_sandglassAttn:
            s_state = self.sandglassAttn.decode(s_state,spatial_token) 
        s_state += spatial_token

        if self.topological_sort_node:
            s_state = s_state[:,self.node_order_rev,:]

        if self.use_timetoken:
            t_state = hidden_state[:,-time_tokens_idx-1:-time_tokens_idx,:]
            t_state += time_tokens[:,-1:,:]

            s_state += t_state

        s_state = self.layer_norm(s_state)

        out = self.out_mlp(s_state)
        if self.use_multiscale_residual_decoder:
            out = self.multiscaleResidualDecoder(out, x)

        return out, other_loss

    def grad_state_dict(self):
        params_to_save = filter(lambda p: p[1].requires_grad, self.named_parameters())
        save_list = [p[0] for p in params_to_save]
        return  {name: param.detach() for name, param in self.state_dict().items() if name in save_list}
        
    
    def save(self, path:str):
        
        selected_state_dict = self.grad_state_dict()
        torch.save(selected_state_dict, path)
    
    def load(self, path:str):

        loaded_params = torch.load(path)
        self.load_state_dict(loaded_params,strict=False)
    
    def params_num(self):
        total_params = sum(p.numel() for p in self.parameters())
        total_params += sum(p.numel() for p in self.buffers())
        
        total_trainable_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad)
        
        return total_params, total_trainable_params

    def setadj(self,adj_mx,dis_mx):

        self.adj_mx = torch.tensor(adj_mx).cuda()
        self.dis_mx = torch.tensor(dis_mx).cuda()
        self.d_mx = self.adj_mx.sum(dim=1)
        N = self.adj_mx.shape[0]
        self.alpha = torch.tensor([1.05] * N).cuda() + torch.softmax(self.d_mx,dim=0)*5 
        self.node_order,self.node_order_rev = topological_sort(adj_mx)


# if __name__ == "__main__":
    
    # model = Phi4ST_GNN(8)

    # data = torch.rand(1,12,8)

    # print(model(x=data))

    # optimizer = torch.optim.Adam(params=filter(lambda x: x.requires_grad ,model.parameters()),lr=1e-3)

    # model.save('test.pth')

    # model.load('test.pth')


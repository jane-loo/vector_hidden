import os
import pickle
import torch
import numpy as np
import argparse
from options import VectorHiDDenConfiguration
from model.vector_decoder import VectorDecoder
import utils

def bitwise_error(decoded, messages):
    decoded_rounded = decoded.detach().cpu().numpy().round().clip(0, 1)
    messages_np = messages.detach().cpu().numpy()
    return np.mean(np.abs(decoded_rounded - messages_np))

def main():
    parser = argparse.ArgumentParser(description='Test decoder on permuted vectors')
    parser.add_argument('--options-file', type=str, required=True, help='Path to options-and-config.pickle')
    parser.add_argument('--checkpoint-file', type=str, required=True, help='Path to decoder weights (.pyt)')
    parser.add_argument('--test-dir', type=str, default='data_vector/test', help='Path to test pkl files')
    parser.add_argument('--device', type=str, default='cpu', help='cpu or cuda')
    args = parser.parse_args()

    device = torch.device(args.device)
    # 加载配置
    train_options, hidden_config, noise_config = utils.load_options(args.options_file)
    decoder = VectorDecoder(hidden_config).to(device)
    # 加载权重
    checkpoint = torch.load(args.checkpoint_file, map_location=device)
    if 'enc-dec-model' in checkpoint:
        enc_dec_state = checkpoint['enc-dec-model']
        decoder_state = {k.replace('decoder.', ''): v for k, v in enc_dec_state.items() if k.startswith('decoder.')}
        decoder.load_state_dict(decoder_state)
    elif 'decoder' in checkpoint:
        decoder.load_state_dict(checkpoint['decoder'])
    else:
        decoder.load_state_dict(checkpoint)
    decoder.eval()

    test_dir = args.test_dir
    pkl_files = [f for f in os.listdir(test_dir) if f.endswith('.pkl')]
    pkl_files.sort()
    for fname in pkl_files:
        with open(os.path.join(test_dir, fname), 'rb') as f:
            data = pickle.load(f)
        permuted_vectors = torch.tensor(data['permuted_vectors']).float().to(device)
        messages = torch.tensor(data['messages']).float().to(device)
        with torch.no_grad():
            decoded = decoder(permuted_vectors)
        mse = torch.nn.functional.mse_loss(decoded, messages).item()
        biterr = bitwise_error(decoded, messages)
        print(f'{fname}: MSE={mse:.4f}, bitwise-error={biterr:.4f}')

if __name__ == '__main__':
    main() 
# python test_permuted.py --options-file runs/my_vector_exp_test 2025.07.21--09-15-10/options-and-config.pickle --checkpoint-file runs/my_vector_exp_test 2025.07.21--09-15-10/checkpoints/my_vector_exp_test--epoch-10.pyt --test-dir data_vector/test --device cpu
// Where the weights, embeddings, test vectors and decoders are fetched from: the Hugging Face repository
// brownvc/R3GAN2-WebGPU (its CDN serves them with CORS). An empty string uses the page's own folder
// (the root, not data/) instead, for local testing.
export const DATA = 'https://huggingface.co/brownvc/R3GAN2-WebGPU/resolve/main/';

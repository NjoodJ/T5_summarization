import tensorflow as tf
from tensorflow.keras.layers import Layer


class AttentionLayer(Layer):

    def build(self, input_shape):
        encoder_shape, decoder_shape = input_shape
        units = int(encoder_shape[-1])

        self.W_a = self.add_weight(name="W_a", shape=(int(encoder_shape[-1]), units), initializer="glorot_uniform")
        self.U_a = self.add_weight(name="U_a", shape=(int(decoder_shape[-1]), units), initializer="glorot_uniform")
        self.V_a = self.add_weight(name="V_a", shape=(units, 1), initializer="glorot_uniform")
        super().build(input_shape)

    def call(self, inputs):
        encoder_outputs, decoder_outputs = inputs

        encoder_proj = tf.einsum("bth,hu->btu", encoder_outputs, self.W_a)
        decoder_proj = tf.einsum("bsh,hu->bsu", decoder_outputs, self.U_a)

        scores = tf.tanh(encoder_proj[:, tf.newaxis, :, :] + decoder_proj[:, :, tf.newaxis, :])
        energy = tf.squeeze(tf.einsum("bstu,uk->bstk", scores, self.V_a), axis=-1)

        weights = tf.nn.softmax(energy, axis=-1)
        context = tf.einsum("bst,bth->bsh", weights, encoder_outputs)

        return context, weights

    def compute_output_shape(self, input_shape):
        encoder_shape, decoder_shape = input_shape
        return (
            (decoder_shape[0], decoder_shape[1], encoder_shape[2]),
            (decoder_shape[0], decoder_shape[1], encoder_shape[1]),
        )

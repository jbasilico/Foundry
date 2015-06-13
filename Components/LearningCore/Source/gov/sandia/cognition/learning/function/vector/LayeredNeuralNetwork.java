/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */

package gov.sandia.cognition.learning.function.vector;

import gov.sandia.cognition.math.DifferentiableEvaluator;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorizableVectorFunction;
import gov.sandia.cognition.util.AbstractCloneableSerializable;
import gov.sandia.cognition.util.ArgumentChecker;
import gov.sandia.cognition.util.ObjectUtil;
import java.util.ArrayList;

/**
 *
 * @author justin
 */
public class LayeredNeuralNetwork
    extends AbstractCloneableSerializable
    implements VectorizableVectorFunction, 
    DifferentiableEvaluator<Vector, Vector, Vector>
{
    private ArrayList<NeuralNetworkLayer> layers;

    @Override
    public LayeredNeuralNetwork clone()
    {
        final LayeredNeuralNetwork result = (LayeredNeuralNetwork) super.clone();
        result.layers = ObjectUtil.cloneSmartElementsAsArrayList(this.layers);
        return result;
    }

    @Override
    public Vector convertToVector()
    {
        Vector result = null;
        for (final NeuralNetworkLayer layer : this.layers)
        {
            final Vector layerParameters = layer.convertToVector();
            if (result == null)
            {
                result = layerParameters.clone();
            }
            else
            {
// TODO: This is inefficient since it copies a lot of data.
                result = result.stack(layerParameters);
            }
        }
        return result;
    }

    @Override
    public void convertFromVector(
        final Vector parameters)
    {
        int index = 0;
        for (final NeuralNetworkLayer layer : this.layers)
        {
// TODO: Ideally there would be a separate function to know the size of the parameter vector.
            final Vector layerParameters = layer.convertToVector();
            final int layerParameterCount = layerParameters.getDimensionality();
            layer.convertFromVector(parameters.subVector(
                index, index + layerParameterCount - 1));
            index += layerParameterCount;
        }
    }

    @Override
    public Vector evaluate(
        final Vector input)
    {
        Vector activation = input;
        for (final NeuralNetworkLayer layer : this.layers)
        {
            activation = layer.evaluate(activation);
        }

        return activation;
    }
    
    protected ArrayList<Vector> evalauteLayerActivations(
        final Vector input)
    {
        final int layerCount = this.layers.size();
        ArrayList<Vector> result = new ArrayList<>(layerCount + 1);
        result.add(input);
        Vector activation = input;
        for (final NeuralNetworkLayer layer : this.layers)
        {
            activation = layer.evaluate(activation);
            result.add(activation);
        }

        return result;
    }

    public ArrayList<NeuralNetworkLayer> getLayers()
    {
        return layers;
    }

    public void setLayers(
        final ArrayList<NeuralNetworkLayer> layers)
    {
        ArgumentChecker.assertIsNotNull("layers", layers);
        this.layers = layers;
    }

    @Override
    public Vector differentiate(
        final Vector input)
    {
throw new UnsupportedOperationException("Not yet implemented");
    }
    
}

/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */

package gov.sandia.cognition.learning.function.vector;

import gov.sandia.cognition.learning.algorithm.gradient.ParameterGradientEvaluator;
import gov.sandia.cognition.math.matrix.Matrix;
import gov.sandia.cognition.math.matrix.MatrixFactory;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorEntry;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.math.matrix.VectorInputEvaluator;
import gov.sandia.cognition.math.matrix.VectorOutputEvaluator;
import gov.sandia.cognition.math.matrix.VectorizableVectorFunction;
import gov.sandia.cognition.util.AbstractCloneableSerializable;
import gov.sandia.cognition.util.ObjectUtil;

/**
 *
 * @author justin
 */
public class FactorizationMachineLayer
    extends AbstractCloneableSerializable
    implements VectorizableVectorFunction,
    VectorInputEvaluator<Vector,Vector>,
    VectorOutputEvaluator<Vector,Vector>,
    ParameterGradientEvaluator<Vector, Vector, Vector>
{
    
    /** The k x d factor matrix (v) with k factors for each dimension.
     *  May be null. */
    protected Matrix factors;
    
    public FactorizationMachineLayer(
        final int dimensionality,
        final int factorCount)
    {
        this(MatrixFactory.getDenseDefault().createMatrix(
            factorCount, dimensionality));
    }

    public FactorizationMachineLayer(
        final Matrix factors)
    {
        super();
        
        this.setFactors(factors);
    }
    
    @Override
    public FactorizationMachineLayer clone()
    {
        final FactorizationMachineLayer clone = (FactorizationMachineLayer) super.clone();
        clone.factors = ObjectUtil.cloneSafe(this.factors);
        return clone;
    }

    @Override
    public Vector convertToVector()
    {
        return this.factors.convertToVector();
    }

    @Override
    public void convertFromVector(
        final Vector parameters)
    {
        this.factors.convertFromVector(parameters);
    }

    @Override
    public Vector evaluate(
        final Vector input)
    {
        final int factorCount = this.getFactorCount();
        final Vector result = VectorFactory.getDenseDefault().createVector(
            factorCount);
        
        // We loop over k to do the performance improvement trick that
        // allows O(kd) computation instead of O(kd^2).
        for (int k = 0; k < factorCount; k++)
        {
            double sum = 0.0;
            double sumSquares = 0.0;
            for (final VectorEntry entry : input)
            {
                final double product = entry.getValue()
                    * this.factors.getElement(k, entry.getIndex());
                sum += product;
                sumSquares += product * product;
            }
            
            final double value = 0.5 * (sum * sum - sumSquares);
            result.set(k, value);
        }
        
        return result;
    }

    @Override
    public Vector computeParameterGradient(
        final Vector input)
    {
        final int d = this.getInputDimensionality();
        final int factorCount = this.getFactorCount();
// TODO: Should we instead be computing a Jackobian?
        final Vector gradient = VectorFactory.getSparseDefault().createVector(
            d * factorCount);
        
        // Compute the gradients per factor.
        int offset = 0;
        for (int k = 0; k < factorCount; k++)
        {
            double sum = 0.0;
            for (final VectorEntry entry : input)
            {
                sum += entry.getValue() * this.factors.getElement(k, 
                    entry.getIndex());
            }
// TODO: Make sure this matches the convertToVector order.
            for (final VectorEntry entry : input)
            {
                final int index = entry.getIndex();
                final double value = entry.getValue();
                final double factorElement = this.factors.getElement(k, index);
                gradient.setElement(offset + index, 
                    value * (sum - value * factorElement));
            }

            offset += d;
        }
        
        return gradient;
    }

    @Override
    public int getInputDimensionality()
    {
        return this.factors == null ? 0 : this.factors.getNumColumns();
    }

    @Override
    public int getOutputDimensionality()
    {
        return this.getFactorCount();
    }

    /**
     * Gets the number of factors in the model.
     * 
     * @return 
     *      The number of factors. Cannot be negative.
     */
    public int getFactorCount()
    {
        return this.factors == null ? 0 : this.factors.getNumRows();
    }
    
    /**
     * Gets the matrix of factors. It represents the pairwise terms in the
     * model.
     * 
     * @return 
     *      The matrix of pairwise factors. May be null.
     */
    public Matrix getFactors()
    {
        return this.factors;
    }

    /**
     * Sets the matrix of factors. It represents the pairwise terms in the
     * model.
     * 
     * @param   factors 
     *      The matrix of pairwise factors. May be null.
     */
    public void setFactors(
        final Matrix factors)
    {
        this.factors = factors;
    }
}

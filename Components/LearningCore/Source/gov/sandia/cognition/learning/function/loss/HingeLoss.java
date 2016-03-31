/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the hinge loss function. It is typically used as an objective
 * function in binary categorization models like Support Vector Machine. The 
 * loss is defined as l(z, y) = max(0, 1 - y * z). Here y is expected to be +1 
 * or -1 for the positive and negative categories.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class HingeLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction, BinaryCategorizationLossFunction
{

    /** An instance of this class. */
    private static HingeLoss INSTANCE = new HingeLoss();
    
    /**
     * Creates a new {@link HingeLoss}.
     */
    public HingeLoss()
    {
        super();
    }
    
    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        return Math.max(0.0, 1.0 - prediction * actual);
    }

    @Override
    public double differentiate(
        final double prediction,
        final double actual)
    {
        final double m = prediction * actual;
        
        if (m < 1.0)
        {
            return -actual;
        }
        else
        {
            return 0.0;
        }
    }
    
    
    @Override
    public double evaluate(
        final double prediction,
        final boolean actual)
    {
        return this.evaluate(prediction, actual ? 1.0 : -1.0);
    }

    @Override
    public double differentiate(
        final double prediction,
        final boolean actual)
    {
        return this.differentiate(prediction, actual ? 1.0 : -1.0);
    }
    
    /**
     * Gets the instance of this class.
     * 
     * @return 
     *      An instance of this class.
     */
    public static HingeLoss getInstance()
    {
        return INSTANCE;
    }
}

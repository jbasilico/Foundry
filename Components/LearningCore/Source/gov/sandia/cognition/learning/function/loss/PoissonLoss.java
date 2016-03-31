/*
 * File:            SigmoidLoss.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the loss function for Poisson regression. It is
 * defined as l(z, y) = z - y log z.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class PoissonLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction
{
    
    /** A singleton instance of this class. */
    private static final PoissonLoss INSTANCE = new PoissonLoss();
    
    /**
     * Creates a new instance of {@link PoissonLoss}.
     */
    public PoissonLoss()
    {
        super();
    }

    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        return prediction - actual * Math.log(prediction);
    }

    @Override
    public double differentiate(
        final double prediction,
        final double actual)
    {
        return prediction - actual;
    }

    
    /**
     * Gets the instance of this class.
     * 
     * @return 
     *      An instance of this class.
     */
    public static PoissonLoss getInstance()
    {
        return INSTANCE;
    }
    
}

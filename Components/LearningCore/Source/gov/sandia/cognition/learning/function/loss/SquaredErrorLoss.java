/*
 * File:            SquaredErrorLoss.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the loss function for squared error. It is used as an objective
 * in regression problems. The loss is half the squared residual, so the
 * derivative with respect to the prediction is the residual.
 *
 * @author  Justin Basilico
 * @since   4.1.0
 */
public class SquaredErrorLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction
{

    /** A singleton instance of this class. */
    private static final SquaredErrorLoss INSTANCE = new SquaredErrorLoss();

    /**
     * Creates a new {@link SquaredErrorLoss}.
     * @since 4.1.0
     */
    public SquaredErrorLoss()
    {
        super();
    }

    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        final double difference = prediction - actual;
        return 0.5 * difference * difference;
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
     * @since 4.1.0
     */
    public static SquaredErrorLoss getInstance()
    {
        return INSTANCE;
    }

}

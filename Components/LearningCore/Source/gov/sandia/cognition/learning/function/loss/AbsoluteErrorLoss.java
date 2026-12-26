/*
 * File:            AbsoluteErrorLoss.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the loss function for absolute error. It is used as an objective
 * in regression problems. The loss is |z - y| with subgradient zero
 * at equality.
 *
 * @author  Justin Basilico
 * @since   4.1.0
 */
public class AbsoluteErrorLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction
{

    /** A singleton instance of this class. */
    private static final AbsoluteErrorLoss INSTANCE = new AbsoluteErrorLoss();

    /**
     * Creates a new {@link AbsoluteErrorLoss}.
     * @since 4.1.0
     */
    public AbsoluteErrorLoss()
    {
        super();
    }

    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        return Math.abs(prediction - actual);
    }

    @Override
    public double differentiate(
        final double prediction,
        final double actual)
    {
        return Math.signum(prediction - actual);
    }

    /**
     * Gets the instance of this class.
     *
     * @return
     *      An instance of this class.
     * @since 4.1.0
     */
    public static AbsoluteErrorLoss getInstance()
    {
        return INSTANCE;
    }

}

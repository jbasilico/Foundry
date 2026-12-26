/*
 * File:            AbsoluteErrorLossTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 *
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Tests {@link AbsoluteErrorLoss}.
 *
 * @author Justin Basilico
 * @since 4.1.0
 */
public class AbsoluteErrorLossTest
{

    /** Random number generator for test. */
    protected Random random = new Random(12333);

    public AbsoluteErrorLossTest()
    {
    }

    /**
     * Test of evaluate method, of class AbsoluteErrorLoss.
     */
    @Test
    public void testEvaluate()
    {
        AbsoluteErrorLoss instance = new AbsoluteErrorLoss();
        assertEquals(0.0, instance.evaluate(0.0, 0.0), 0.0);
        assertEquals(1.0, instance.evaluate(0.0, 1.0), 0.0);
        assertEquals(1.0, instance.evaluate(0.0, -1.0), 0.0);
        assertEquals(0.5, instance.evaluate(0.5, 0.0), 0.0);
        assertEquals(0.5, instance.evaluate(0.5, 1.0), 0.0);
        assertEquals(1.5, instance.evaluate(0.5, -1.0), 0.0);
        assertEquals(1.0, instance.evaluate(1.0, 0.0), 0.0);
        assertEquals(0.0, instance.evaluate(1.0, 1.0), 0.0);
        assertEquals(2.0, instance.evaluate(1.0, -1.0), 0.0);
        assertEquals(0.5, instance.evaluate(-0.5, 0.0), 0.0);
        assertEquals(1.5, instance.evaluate(-0.5, 1.0), 0.0);
        assertEquals(0.5, instance.evaluate(-0.5, -1.0), 0.0);
        assertEquals(1.0, instance.evaluate(-1.0, 0.0), 0.0);
        assertEquals(0.0, instance.evaluate(-1.0, -1.0), 0.0);
        assertEquals(2.0, instance.evaluate(-1.0, 1.0), 0.0);

        assertEquals(2.2, instance.evaluate(-1.1, 1.1), 0.0);
    }

    /**
     * Test of differentiate method, of class AbsoluteErrorLoss.
     */
    @Test
    public void testDifferentiate()
    {
        AbsoluteErrorLoss instance = new AbsoluteErrorLoss();
        assertEquals(0.0, instance.differentiate(0.0, 0.0), 0.0);
        assertEquals(-1.0, instance.differentiate(0.0, 1.0), 0.0);
        assertEquals(1.0, instance.differentiate(0.0, -1.0), 0.0);
        assertEquals(1.0, instance.differentiate(0.5, 0.0), 0.0);
        assertEquals(-1.0, instance.differentiate(0.5, 1.0), 0.0);
        assertEquals(1.0, instance.differentiate(0.5, -1.0), 0.0);
        assertEquals(1.0, instance.differentiate(1.0, 0.0), 0.0);
        assertEquals(0.0, instance.differentiate(1.0, 1.0), 0.0);
        assertEquals(1.0, instance.differentiate(1.0, -1.0), 0.0);
        assertEquals(-1.0, instance.differentiate(-0.5, 0.0), 0.0);
        assertEquals(-1.0, instance.differentiate(-0.5, 1.0), 0.0);
        assertEquals(1.0, instance.differentiate(-0.5, -1.0), 0.0);
        assertEquals(-1.0, instance.differentiate(-1.0, 0.0), 0.0);
        assertEquals(0.0, instance.differentiate(-1.0, -1.0), 0.0);
        assertEquals(-1.0, instance.differentiate(-1.0, 1.0), 0.0);

        assertTrue(Double.isNaN(instance.differentiate(Double.NaN, 1.0)));
        assertEquals(1.0,
            instance.differentiate(Double.POSITIVE_INFINITY, 0.0), 0.0);
        assertEquals(-1.0,
            instance.differentiate(0.0, Double.POSITIVE_INFINITY), 0.0);

        for (int i = 0; i < 100; i++)
        {
            LossTestUtil.checkPredictionGradient(instance,
                this.random.nextGaussian(), this.random.nextGaussian(),
                1e-4, 1e-10);
        }
    }

    /**
     * Test of getInstance method, of class AbsoluteErrorLoss.
     */
    @Test
    public void testGetInstance()
    {
        AbsoluteErrorLoss instance = AbsoluteErrorLoss.getInstance();
        assertNotNull(instance);
        assertSame(instance, AbsoluteErrorLoss.getInstance());
    }

}
